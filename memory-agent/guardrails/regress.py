"""General-skills regression check (lane L14): did memory training cost general skills?

Runs one fixed suite against any OpenAI-compatible server, one model at a time, and compares a
base model with one or more candidates, paired by item, with a bootstrap CI per skill.

The suite (L14.1; fixed, change it only with a recorded decision):

    skill   data                                              n      score
    ifeval  google/IFEval via lm-eval 0.4.13 (guardrails.ifeval)  541  prompt_level_strict_acc
    gsm8k   openai/gsm8k main test, 500 drawn with seed 0      500    last number == gold
    mmlu    cais/mmlu all test, 20 per subject x 57, seed 0    1,140  first standalone A-D
    bfcl    BFCL v3 simple (400) + multiple (200)              600    AST match, own scorer

- GSM8K: 0-shot chat, the question then "think step by step, end with 'The answer is N'". Score:
  the last number in the reply (commas and $ dropped) equals the gold number, compared as numbers.
- MMLU: 0-shot chat, the question with options A-D, asked for one letter. Parse the first
  standalone A, B, C or D; a reply with none is a parse failure, counted wrong and reported apart.
- BFCL: the functions go out as OpenAI `tools` (BFCL types such as dict, float and tuple converted
  to JSON schema; dots in names become underscores, as BFCL's own FC handlers do), and the reply's
  `tool_calls` are scored against BFCL's possible answers: exactly one call, the right function,
  every required argument, no argument outside the schema, each value among the possible values
  (strings compared after BFCL's normalisation, an int accepted for a float, an omitted optional
  argument accepted when "" is a possible value). No judge. A reply with no `tool_calls` is wrong
  (recorded as `no_tool_call`, with whether the text looked like a call).
- All skills: temperature 0, seed 0, one run; max_tokens 1024 (IFEval keeps lm-eval's 1,280).
- Gate: a candidate fails a skill when its score is more than 2.0 points (absolute) below base,
  on the point estimate. The paired bootstrap 95% CI and McNemar's exact p (both from
  `guardrails.ifeval`) are reported beside it.

Data comes from the Hub as the exact files named in `SOURCES`, is sampled deterministically and is
cached as `items/<skill>.jsonl` (with a manifest of sha256s and source revisions) under `--data`.

    # one model (a vLLM, mlx_lm.server, llama.cpp ... server); --limit N per skill for a smoke
    python -m guardrails.regress run --name base --model Qwen/Qwen3-4B-Instruct-2507 \\
        --base-url http://localhost:8000/v1 --out reports/regress/base
    # base against candidates: table, per-skill PASS/FAIL, one JSON with the CIs
    python -m guardrails.regress compare --base reports/regress/base \\
        --candidate reports/regress/sft-v2 --candidate reports/regress/rl-300 --out reports/regress

`run` writes `<out>/<skill>.jsonl` (one row per item) and `<out>/summary.json`; it resumes, skipping
items already answered. The Modal job is `modal run modal/train.py::regress`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from guardrails import ifeval  # noqa: E402

SKILLS = ("ifeval", "gsm8k", "mmlu", "bfcl")
SEED = 0
GSM8K_N = 500
MMLU_PER_SUBJECT = 20
MMLU_SUBJECTS = 57
MAX_TOKENS = 1024
TEMPERATURE = 0.0
TOLERANCE = 2.0  # points, absolute
BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_CATEGORIES = ("simple", "multiple")
SOURCES = {
    "gsm8k": [("openai/gsm8k", "main/test-00000-of-00001.parquet")],
    "mmlu": [("cais/mmlu", "all/test-00000-of-00001.parquet")],
    "bfcl": [
        (BFCL_REPO, f"{d}BFCL_v3_{c}.json")
        for c in BFCL_CATEGORIES
        for d in ("", "possible_answer/")
    ],
}
EXPECTED_N = {
    "ifeval": 541,
    "gsm8k": GSM8K_N,
    "mmlu": MMLU_PER_SUBJECT * MMLU_SUBJECTS,
    "bfcl": 600,
}
GATE = ifeval.GATE  # the key paired() bootstraps; every skill's per-item score goes under it

GSM8K_PROMPT = (
    "{question}\n\nThink step by step, then end your reply with 'The answer is N', "
    "where N is the final number."
)
MMLU_PROMPT = (
    "The following is a multiple choice question about {subject}.\n\n{question}\n\n{options}\n\n"
    "Answer with the letter of the correct option (A, B, C or D) only."
)
LETTERS = "ABCD"


# ---------------------------------------------------------------- data


def sample_gsm8k(rows: list[dict], n: int = GSM8K_N, seed: int = SEED) -> list[dict]:
    """`n` test questions drawn with `seed`, in file order."""
    idx = sorted(random.Random(seed).sample(range(len(rows)), min(n, len(rows))))
    return [
        {"id": f"gsm8k-{i}", "question": rows[i]["question"], "gold": gsm8k_gold(rows[i]["answer"])}
        for i in idx
    ]


def gsm8k_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def sample_mmlu(rows: list[dict], per_subject: int = MMLU_PER_SUBJECT, seed: int = SEED) -> list:
    """`per_subject` test questions from each subject (subjects in sorted order, one rng)."""
    by_subject: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_subject.setdefault(r["subject"], []).append(i)
    rng = random.Random(seed)
    items = []
    for subject in sorted(by_subject):
        pool = by_subject[subject]
        if len(pool) < per_subject:
            raise ValueError(f"mmlu {subject}: {len(pool)} items < {per_subject}")
        for i in sorted(rng.sample(pool, per_subject)):
            r = rows[i]
            items.append(
                {
                    "id": f"mmlu-{i}",
                    "subject": subject,
                    "question": r["question"],
                    "choices": list(r["choices"]),
                    "gold": LETTERS[int(r["answer"])],
                }
            )
    return items


def join_bfcl(questions: list[dict], answers: list[dict], category: str) -> list[dict]:
    truth = {a["id"]: a["ground_truth"] for a in answers}
    missing = [q["id"] for q in questions if q["id"] not in truth]
    if missing:
        raise ValueError(f"bfcl {category}: no possible answer for {missing[:3]}")
    return [
        {
            "id": q["id"],
            "category": category,
            "messages": q["question"][0],
            "functions": q["function"],
            "ground_truth": truth[q["id"]],
        }
        for q in questions
    ]


def _download(repo: str, filename: str, cache: Path) -> tuple[Path, str]:
    """A dataset file from the Hub, and the commit it came from (the snapshot folder's name)."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=str(cache / "hf")))
    parts = path.parts
    rev = parts[parts.index("snapshots") + 1] if "snapshots" in parts else "unknown"
    return path, rev


def _read_parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_items(skill: str, cache: Path) -> tuple[list[dict], list[dict]]:
    """(items, sources) for one skill, downloaded from the Hub."""
    sources = []
    files = []
    for repo, filename in SOURCES[skill]:
        path, rev = _download(repo, filename, cache)
        files.append(path)
        sources.append({"repo": repo, "file": filename, "revision": rev})
    if skill == "gsm8k":
        items = sample_gsm8k(_read_parquet(files[0]))
    elif skill == "mmlu":
        items = sample_mmlu(_read_parquet(files[0]))
    elif skill == "bfcl":
        items = []
        for k, category in enumerate(BFCL_CATEGORIES):
            items += join_bfcl(_read_jsonl(files[2 * k]), _read_jsonl(files[2 * k + 1]), category)
    else:
        raise ValueError(skill)
    return items, sources


def _sha(items: list[dict]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it, sort_keys=True, ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()


def load_items(skill: str, data: Path) -> list[dict]:
    """Cached items for a skill, built (and the manifest updated) on first use."""
    folder = data / "items"
    path = folder / f"{skill}.jsonl"
    if path.exists():
        return _read_jsonl(path)
    items, sources = build_items(skill, data)
    if len(items) != EXPECTED_N[skill]:
        raise SystemExit(f"{skill}: built {len(items)} items, expected {EXPECTED_N[skill]}")
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    tmp.rename(path)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[skill] = {"n": len(items), "sha256": _sha(items), "sources": sources}
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return items


# ---------------------------------------------------------------- prompts and parsing


def gsm8k_messages(item: dict) -> list[dict]:
    return [{"role": "user", "content": GSM8K_PROMPT.format(question=item["question"])}]


def mmlu_messages(item: dict) -> list[dict]:
    options = "\n".join(f"{LETTERS[k]}. {c}" for k, c in enumerate(item["choices"]))
    subject = item["subject"].replace("_", " ")
    text = MMLU_PROMPT.format(subject=subject, question=item["question"], options=options)
    return [{"role": "user", "content": text}]


_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+")


def last_number(text: str | None) -> float | None:
    """The last number in `text` (thousands commas allowed), or None."""
    found = _NUMBER.findall(text or "")
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def score_gsm8k(item: dict, reply: str | None) -> dict:
    pred = last_number(reply)
    gold = float(item["gold"])
    return {
        "pred": pred,
        "gold": item["gold"],
        "correct": pred is not None and abs(pred - gold) < 1e-6,
        "parse_fail": pred is None,
    }


_LETTER = re.compile(r"\b([ABCD])\b")


def first_letter(text: str | None) -> str | None:
    m = _LETTER.search(text or "")
    return m.group(1) if m else None


def score_mmlu(item: dict, reply: str | None) -> dict:
    pred = first_letter(reply)
    return {
        "pred": pred,
        "gold": item["gold"],
        "correct": pred == item["gold"],
        "parse_fail": pred is None,
    }


# ---------------------------------------------------------------- BFCL

BFCL_TYPES = {
    "dict": "object",
    "object": "object",
    "float": "number",
    "number": "number",
    "integer": "integer",
    "int": "integer",
    "string": "string",
    "str": "string",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "tuple": "array",
    "any": None,  # no type constraint
}
_STRIP = re.compile(r"[ ,./\-_*^]")


def tool_name(name: str) -> str:
    return name.replace(".", "_")


def to_json_schema(schema):
    """A BFCL parameter schema as JSON schema: BFCL type names mapped, `optional` dropped."""
    if isinstance(schema, list):
        return [to_json_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "optional":
            continue
        if key == "type" and isinstance(value, str):
            mapped = BFCL_TYPES.get(value)
            if mapped:
                out["type"] = mapped
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {k: to_json_schema(v) for k, v in value.items()}
        elif key in ("items", "additionalProperties") and isinstance(value, dict | list):
            out[key] = to_json_schema(value)
        else:
            out[key] = value
    return out


def bfcl_tools(functions: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool_name(f["name"]),
                "description": f.get("description", ""),
                "parameters": to_json_schema(f.get("parameters", {"type": "dict"})),
            },
        }
        for f in functions
    ]


def _norm(s: str) -> str:
    return _STRIP.sub("", s).lower().replace("'", '"')


def _is_num(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool)


def value_equal(value, possible, expected: str | None = None) -> bool:
    """One model value against one possible value, BFCL-style."""
    if isinstance(possible, dict):  # nested: each key maps to a list of possible values
        if not isinstance(value, dict) or set(value) - set(possible):
            return False
        return all(
            value_in(value[k], opts) if k in value else "" in opts for k, opts in possible.items()
        )
    if isinstance(possible, bool) or isinstance(value, bool):
        return isinstance(value, bool) and isinstance(possible, bool) and value == possible
    if isinstance(possible, str):
        return isinstance(value, str) and _norm(value) == _norm(possible)
    if _is_num(possible):
        if not _is_num(value):
            return False
        if isinstance(value, float) and isinstance(possible, int) and expected != "float":
            return False  # a float where an integer is expected
        return abs(float(value) - float(possible)) < 1e-9
    if isinstance(possible, list):
        return (
            isinstance(value, list)
            and len(value) == len(possible)
            and all(value_equal(v, p) for v, p in zip(value, possible, strict=True))
        )
    return value == possible


def value_in(value, possibles: list, expected: str | None = None) -> bool:
    return any(value_equal(value, p, expected) for p in possibles if p != "")


def find_function(functions: list[dict], gt_name: str) -> dict:
    """The function a possible answer names. A few BFCL answers drop the namespace
    ("find_closest" for "restaurant_search.find_closest"): then the one function ending in it."""
    exact = [f for f in functions if f["name"] == gt_name]
    suffix = [f for f in functions if f["name"].endswith("." + gt_name)]
    found = exact or suffix
    if len(found) != 1:
        raise ValueError(
            f"bfcl: answer names {gt_name!r}, functions {[f['name'] for f in functions]}"
        )
    return found[0]


def bfcl_match(calls: list[tuple[str, dict]], item: dict) -> tuple[bool, str]:
    """(correct, reason) for a reply's tool calls against the item's possible answers."""
    truth = item["ground_truth"]
    if not calls:
        return False, "no_tool_call"
    if len(calls) != len(truth):
        return False, f"call_count:{len(calls)}!={len(truth)}"
    (gt,) = truth  # simple and multiple have exactly one expected call
    ((gt_name, gt_params),) = gt.items()
    func = find_function(item["functions"], gt_name)
    name, args = calls[0]
    if name not in (func["name"], tool_name(func["name"])):
        return False, f"wrong_function:{name}"
    if not isinstance(args, dict):
        return False, "args_not_object"
    props = func.get("parameters", {}).get("properties", {})
    for req in func.get("parameters", {}).get("required", []):
        if req not in args:
            return False, f"missing_required:{req}"
    for key in args:
        if key not in props or key not in gt_params:
            return False, f"unexpected_param:{key}"
    for key, opts in gt_params.items():
        if key in args:
            if not value_in(args[key], opts, props.get(key, {}).get("type")):
                return False, f"wrong_value:{key}"
        elif "" not in opts:
            return False, f"missing_optional:{key}"
    return True, "ok"


def parse_tool_calls(message: dict) -> tuple[list[tuple[str, object]], str | None]:
    """[(name, args)] from an OpenAI chat message, and an error when arguments aren't JSON."""
    calls = []
    for c in message.get("tool_calls") or []:
        fn = c.get("function") or {}
        raw = fn.get("arguments")
        try:
            args = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except json.JSONDecodeError:
            return calls, "bad_arguments_json"
        calls.append((fn.get("name", ""), args))
    return calls, None


def score_bfcl(item: dict, message: dict) -> dict:
    calls, err = parse_tool_calls(message)
    if err:
        correct, reason = False, err
    else:
        correct, reason = bfcl_match(calls, item)
    text = message.get("content") or ""
    return {
        "pred": [[n, a] for n, a in calls],
        "correct": correct,
        "reason": reason,
        "parse_fail": reason in ("no_tool_call", "bad_arguments_json"),
        "call_in_text": not calls and ("<tool_call>" in text or '"name"' in text),
    }


# ---------------------------------------------------------------- serving


def chat(base_url: str, payload: dict, timeout: float = 300, retries: int = 3) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode()
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (our server)
                return json.loads(r.read())
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError


def request_for(skill: str, item: dict, model: str) -> dict:
    payload = {"model": model, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "seed": SEED}
    if skill == "gsm8k":
        payload["messages"] = gsm8k_messages(item)
    elif skill == "mmlu":
        payload["messages"] = mmlu_messages(item)
    elif skill == "bfcl":
        payload["messages"] = item["messages"]
        payload["tools"] = bfcl_tools(item["functions"])
        payload["tool_choice"] = "auto"
    else:
        raise ValueError(skill)
    return payload


def answer(skill: str, item: dict, model: str, base_url: str) -> dict:
    resp = chat(base_url, request_for(skill, item, model))
    choice = resp["choices"][0]
    message = choice.get("message") or {}
    if skill == "bfcl":
        scored = score_bfcl(item, message)
    elif skill == "gsm8k":
        scored = score_gsm8k(item, message.get("content"))
    else:
        scored = score_mmlu(item, message.get("content"))
    return {
        "id": item["id"],
        **({"category": item["category"]} if skill == "bfcl" else {}),
        **scored,
        "reply": message.get("content"),
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": (resp.get("usage") or {}).get("completion_tokens"),
    }


def run_skill(skill, items, model, base_url, out: Path, workers: int) -> list[dict]:
    """Answer every item not yet in `out/<skill>.jsonl`, appending rows as they finish."""
    path = out / f"{skill}.jsonl"
    done = {r["id"]: r for r in _read_jsonl(path)} if path.exists() else {}
    todo = [it for it in items if it["id"] not in done]
    start = time.time()
    with open(path, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(answer, skill, it, model, base_url) for it in todo]
        for fut in cf.as_completed(futures):
            row = fut.result()
            done[row["id"]] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"{skill}: {len(todo)} answered, {len(done)} total, {time.time() - start:.0f} s")
    order = {it["id"]: k for k, it in enumerate(items)}
    return sorted((r for r in done.values() if r["id"] in order), key=lambda r: order[r["id"]])


def run_ifeval(model, base_url, out: Path, limit: int | None, lm_eval_bin: str) -> list[dict]:
    """IFEval through `guardrails.ifeval`'s lm-eval command; rows from its samples file."""
    folder = out / "ifeval"
    samples = ifeval.find_samples(folder) if folder.exists() else None
    if samples is None:
        cmd = ifeval.lm_eval_args(
            "openai", model, folder, base_url=base_url, limit=limit, concurrency=32
        )
        cmd[0] = lm_eval_bin
        print("$", shlex.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        samples = ifeval.find_samples(folder)
        if samples is None:
            raise SystemExit(f"lm-eval wrote no samples under {folder}")
    rows = ifeval.load_samples(samples)
    return [
        {"id": f"ifeval-{i}", "correct": bool(r[GATE]), **{m: r[m] for m in r}}
        for i, r in sorted(rows.items())
    ]


def summarize(skill: str, rows: list[dict]) -> dict:
    n = len(rows)
    s = {
        "n": n,
        "score": sum(r["correct"] for r in rows) / n if n else float("nan"),
        "parse_failures": sum(bool(r.get("parse_fail")) for r in rows),
        "truncated": sum(r.get("finish_reason") == "length" for r in rows),
    }
    if skill == "bfcl":
        reasons: dict[str, int] = {}
        for r in rows:
            reasons[r["reason"].split(":")[0]] = reasons.get(r["reason"].split(":")[0], 0) + 1
        s["reasons"] = dict(sorted(reasons.items()))
        s["call_in_text"] = sum(bool(r.get("call_in_text")) for r in rows)
        for c in BFCL_CATEGORIES:
            sub = [r for r in rows if r.get("category") == c]
            if sub:
                s[f"score_{c}"] = sum(r["correct"] for r in sub) / len(sub)
    if skill == "ifeval":
        for m in ifeval.METRICS:
            if all(m in r for r in rows) and rows:
                s[m] = ifeval._metric(rows, m)
    return s


def run(args: argparse.Namespace) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    skills = args.skills.split(",")
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update(
        {
            "name": args.name,
            "model": args.model,
            "limit": args.limit,
            "settings": {
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
                "seed": SEED,
                "ifeval_max_tokens": "lm-eval default (1280)",
            },
        }
    )
    summary.setdefault("skills", {})
    for skill in skills:
        start = time.time()
        if skill == "ifeval":
            rows = run_ifeval(args.model, args.base_url, out, args.limit, args.lm_eval_bin)
        else:
            items = load_items(skill, args.data)
            if args.limit:
                items = items[: args.limit]
            rows = run_skill(skill, items, args.model, args.base_url, out, args.workers)
        if args.limit is None and len(rows) != EXPECTED_N[skill]:
            raise SystemExit(f"{skill}: {len(rows)} rows, expected {EXPECTED_N[skill]}")
        s = summarize(skill, rows)
        s["seconds"] = round(time.time() - start)
        summary["skills"][skill] = s
        summary_path.write_text(json.dumps(summary, indent=1))
        print(f"{args.name} {skill}: {100 * s['score']:.1f} (n={s['n']})", flush=True)
    manifest = args.data / "items" / "manifest.json"
    if manifest.exists():
        summary["data"] = json.loads(manifest.read_text())
        summary_path.write_text(json.dumps(summary, indent=1))
    return 0


def complete(out: Path, skills: list[str], limit: int | None) -> bool:
    """True when `out/summary.json` already holds every skill at full size (or at `limit`)."""
    path = out / "summary.json"
    if not path.exists():
        return False
    summary = json.loads(path.read_text())
    if (summary.get("limit") or None) != (limit or None):
        return False
    done = summary.get("skills", {})
    return all(
        skill in done and done[skill]["n"] == (limit or EXPECTED_N[skill]) for skill in skills
    )


def prepare(args: argparse.Namespace) -> int:
    for skill in args.skills.split(","):
        if skill == "ifeval":
            continue
        items = load_items(skill, args.data)
        print(f"{skill}: {len(items)} items, sha256 {_sha(items)[:12]}")
    return 0


# ---------------------------------------------------------------- compare


def load_rows(folder: Path, skill: str) -> dict[str, dict]:
    if skill == "ifeval":
        samples = ifeval.find_samples(folder / "ifeval")
        if samples is None:
            return {}
        return {f"ifeval-{i}": {GATE: r[GATE]} for i, r in ifeval.load_samples(samples).items()}
    path = folder / f"{skill}.jsonl"
    if not path.exists():
        return {}
    return {r["id"]: {GATE: bool(r["correct"])} for r in _read_jsonl(path)}


def gate(delta: float, tolerance: float = TOLERANCE) -> bool:
    """PASS when the candidate is at most `tolerance` points below base (point estimate)."""
    return delta * 100 >= -tolerance - 1e-9


def compare_skill(base: dict, cand: dict, tolerance: float = TOLERANCE) -> dict:
    """Paired bootstrap (guardrails.ifeval.paired) of one binary per-item score."""
    if set(base) != set(cand):
        raise SystemExit(
            f"item sets differ: {len(set(base) - set(cand))} only in base, "
            f"{len(set(cand) - set(base))} only in candidate"
        )
    p = ifeval.paired(base, cand)
    m = p["metrics"][GATE]
    return {
        "n": p["prompts"],
        "base": m["base"],
        "candidate": m["candidate"],
        "delta": m["delta"],
        "ci95": m["ci95"],
        "flips": p["flips"],
        "passed": gate(m["delta"], tolerance),
    }


def compare(base_dir: Path, cand_dirs: list[Path], out: Path, tolerance: float) -> int:
    def name(d: Path) -> str:
        s = d / "summary.json"
        return json.loads(s.read_text()).get("name", d.name) if s.exists() else d.name

    result: dict = {
        "tolerance_points": tolerance,
        "base": {"name": name(base_dir), "dir": str(base_dir)},
        "candidates": [],
        "skills": {},
    }
    summaries = {}
    for d in [base_dir, *cand_dirs]:
        s = d / "summary.json"
        summaries[str(d)] = json.loads(s.read_text()) if s.exists() else {}
    for d in cand_dirs:
        result["candidates"].append({"name": name(d), "dir": str(d)})
    all_pass = True
    for skill in SKILLS:
        base = load_rows(base_dir, skill)
        if not base:
            print(f"{skill}: no base rows, skipped")
            result["skills"][skill] = {"missing": "base"}
            all_pass = False
            continue
        entry: dict = {"n": len(base), "base": None, "candidates": {}}
        for d in cand_dirs:
            cand = load_rows(d, skill)
            if not cand:
                entry["candidates"][name(d)] = {"missing": True, "passed": False}
                all_pass = False
                continue
            c = compare_skill(base, cand, tolerance)
            entry["base"] = c["base"]
            extra = summaries[str(d)].get("skills", {}).get(skill, {})
            c["parse_failures"] = extra.get("parse_failures")
            entry["candidates"][name(d)] = c
            all_pass &= c["passed"]
        entry["base_parse_failures"] = (
            summaries[str(base_dir)].get("skills", {}).get(skill, {}).get("parse_failures")
        )
        result["skills"][skill] = entry
    result["passed"] = all_pass
    out.mkdir(parents=True, exist_ok=True)
    md = render(result)
    print(md)
    (out / "compare.json").write_text(json.dumps(result, indent=1))
    (out / "compare.md").write_text(md)
    return 0 if all_pass else 1


def render(result: dict) -> str:
    names = [c["name"] for c in result["candidates"]]
    base_name = result["base"]["name"]
    head = ["skill", "n", base_name, *names]
    head += [f"{n} - base [95% CI]" for n in names] + [f"{n} gate" for n in names]
    lines = [
        "## General-skills regression check (L14)",
        "",
        f"Paired by item. Gate: a candidate fails a skill when it is more than "
        f"{result['tolerance_points']:g} points below {base_name} (point estimate). "
        "CI: paired bootstrap, 2,000 resamples, seed 0.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * 2 + "---:|" * (len(head) - 2),
    ]
    for skill, e in result["skills"].items():
        if "missing" in e:
            lines.append(f"| {skill} | missing ({e['missing']}) |")
            continue
        cells = [skill, str(e["n"]), _pct(e["base"])]
        cs = [e["candidates"].get(n, {"missing": True}) for n in names]
        cells += ["missing" if "missing" in c else _pct(c["candidate"]) for c in cs]
        for c in cs:
            if "missing" in c:
                cells.append("-")
            else:
                lo, hi = c["ci95"]
                cells.append(f"{100 * c['delta']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        cells += ["FAIL" if "missing" in c or not c["passed"] else "PASS" for c in cs]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"Overall: **{'PASS' if result['passed'] else 'FAIL'}**"]
    return "\n".join(lines) + "\n"


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


# ---------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    default_data = HERE / "reports" / "regress" / "data"

    p = sub.add_parser("run", help="run the suite against one served model")
    p.add_argument("--name", required=True, help="label in the summary and the table")
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--base-url", required=True, help="OpenAI-compatible /v1 URL")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=default_data, help="item cache folder")
    p.add_argument("--skills", default=",".join(SKILLS))
    p.add_argument("--limit", type=int, default=None, help="items per skill, for a smoke run")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--lm-eval-bin", default="lm_eval")

    q = sub.add_parser("prepare", help="download, sample and cache the items")
    q.add_argument("--data", type=Path, default=default_data)
    q.add_argument("--skills", default=",".join(SKILLS))

    c = sub.add_parser("compare", help="base vs candidates: table, PASS/FAIL, JSON with CIs")
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--candidate", type=Path, action="append", required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--tolerance", type=float, default=TOLERANCE, help="points, absolute")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        return run(args)
    if args.cmd == "prepare":
        return prepare(args)
    return compare(args.base, args.candidate, args.out, args.tolerance)


if __name__ == "__main__":
    sys.exit(main())
