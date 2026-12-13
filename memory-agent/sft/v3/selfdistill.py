"""General SFT rows by self-distillation: Qwen3-4B-Instruct-2507's own greedy answers, verified.

SFT v2 trained on memory-tool conversations only and lost 3.3 IFEval points. Replaying the base
model's own answers to general prompts, kept only when they verify, keeps
its instruction-following style in the mix without any other model's outputs.

    python -m sft.v3.selfdistill prompts --index idx.json.gz --out prompts.jsonl \
        --n-if 900 --n-math 450
    python -m sft.v3.selfdistill generate --prompts prompts.jsonl \
        --base-url http://127.0.0.1:8080/v1 --out answers.jsonl   # resumable, one row per prompt
    python -m sft.v3.selfdistill filter --answers answers.jsonl --out general.jsonl

Sources (license checked on the Hub dataset card, Dec 6 2026; both are train data, never the
items we evaluate on, and the contamination index drops any prompt that overlaps one anyway):

- allenai/RLVR-IFeval (ODC-BY 1.0): prompts with one IFEval-style constraint and a machine-checkable
  `ground_truth`; we use the prompts and the constraint only (its prompts come from Tulu SFT data;
  the card also carries the Llama 2 license for that part).
- openai/gsm8k main **train** split (MIT): kept when the answer's last number equals the gold.

`generate` talks to any OpenAI-compatible endpoint: `mlx_lm.server` on the Mac (free) or vLLM.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from sft.v3 import ifcheck  # noqa: E402
from sft.v3.contamination import Index  # noqa: E402

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SOURCES = {
    "ifeval-like": {"repo": "allenai/RLVR-IFeval", "file": "data/train-00000-of-00001.parquet",
                    "license": "odc-by-1.0"},
    "gsm8k-train": {"repo": "openai/gsm8k", "file": "main/train-00000-of-00001.parquet",
                    "license": "mit"},
}  # fmt: skip
MAX_TOKENS = 2048


def _download(source: str, cache: Path) -> tuple[list[dict], str]:
    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    s = SOURCES[source]
    path = Path(hf_hub_download(s["repo"], s["file"], repo_type="dataset", cache_dir=str(cache)))
    rev = path.parts[path.parts.index("snapshots") + 1] if "snapshots" in path.parts else "unknown"
    return pq.read_table(path).to_pylist(), rev


def gsm8k_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def if_prompt_rows(rows: list[dict], rev: str) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        msgs = r["messages"]
        msgs = json.loads(msgs) if isinstance(msgs, str) else msgs
        user = [m for m in msgs if m.get("role") == "user"]
        gt = r["ground_truth"]
        gt = json.loads(gt) if isinstance(gt, str) else gt
        if len(user) != 1 or not isinstance(gt, dict):
            continue
        out.append({
            "id": f"ifeval-like-{i}", "source": "ifeval-like", "revision": rev,
            "license": SOURCES["ifeval-like"]["license"], "prompt": user[0]["content"],
            "ground_truth": gt, "constraint": r.get("constraint") or "",
        })  # fmt: skip
    return out


def math_prompt_rows(rows: list[dict], rev: str) -> list[dict]:
    return [
        {"id": f"gsm8k-train-{i}", "source": "gsm8k-train", "revision": rev,
         "license": SOURCES["gsm8k-train"]["license"], "prompt": r["question"],
         "gold": gsm8k_gold(r["answer"])}
        for i, r in enumerate(rows)
    ]  # fmt: skip


def checkable(row: dict) -> bool:
    """A constraint row we can verify: a dry check on an empty answer must not return None."""
    return ifcheck.check(row["ground_truth"], row["constraint"], "x") is not None


def task_text(row: dict) -> str:
    """The prompt without its constraint sentence, for the contamination check.

    The constraint sentences are IFEval's own instruction templates ("Your answer must contain a
    title, wrapped in double angular brackets, ..."), so every IFEval-style prompt shares 13-grams
    with IFEval's items through them. What must not overlap is the task; the whole prompt is still
    checked for an exact match.
    """
    template = row.get("constraint") or ""
    if not template:
        return row["prompt"]
    pattern = re.escape(template.strip())
    pattern = re.sub(r"\\\{[^}]*\\\}", ".+?", pattern)  # {N}, {keyword1}, ... match anything
    return re.sub(pattern, " ", row["prompt"], count=1, flags=re.S)


def contaminated(row: dict, index: Index) -> bool:
    from sft.v3.contamination import _h, normalize  # noqa: PLC0415

    if _h(" ".join(normalize(row["prompt"]))) in index.exact:
        return True
    return index.hit(task_text(row))


def pick(rows: list[dict], n: int, seed: int, index: Index | None) -> tuple[list[dict], int]:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    kept, dropped = [], 0
    for r in rows:
        if len(kept) >= n:
            break
        if index is not None and contaminated(r, index):
            dropped += 1
            continue
        kept.append(r)
    return kept, dropped


def last_number(text: str | None) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text or "")
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def passes(row: dict, answer: str | None) -> bool:
    if not answer or not answer.strip():
        return False
    if row["source"] == "gsm8k-train":
        got = last_number(answer)
        try:
            return got is not None and float(got) == float(str(row["gold"]).replace(",", ""))
        except ValueError:
            return False
    return ifcheck.check(row["ground_truth"], row["constraint"], answer) is True


def chat(base_url: str, model: str, prompt: str, timeout: float = 600) -> str | None:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": MAX_TOKENS}  # fmt: skip
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )  # fmt: skip
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (local endpoint)
        data = json.load(r)
    choice = data["choices"][0]
    if choice.get("finish_reason") == "length":
        return None  # cut off: never a training target
    return choice["message"].get("content")


def to_sft_row(row: dict, answer: str) -> dict:
    """Same keys, same order as teacher.py's rows; no tools (IFEval and GSM8K run without them)."""
    return {
        "id": row["id"],
        "messages": [{"role": "user", "content": row["prompt"]},
                     {"role": "assistant", "content": answer}],
        "tools": [],
        "episode_id": None,
        "objective": 1.0,
        "probe_id": None,
        "category": "general",
        "generated_with": [MODEL],
    }  # fmt: skip


def cmd_prompts(args: argparse.Namespace) -> int:
    index = Index.load(args.index) if args.index else None
    if index is None and not args.no_index:
        raise SystemExit("--index is required (or --no-index for a fixture dry run)")
    if args.fixtures:
        ife = [json.loads(x) for x in args.fixtures[0].read_text().split("\n") if x.strip()]
        gsm = [json.loads(x) for x in args.fixtures[1].read_text().split("\n") if x.strip()]
        ife_rows, gsm_rows = if_prompt_rows(ife, "fixture"), math_prompt_rows(gsm, "fixture")
    else:
        raw, rev = _download("ifeval-like", args.cache)
        ife_rows = if_prompt_rows(raw, rev)
        raw, rev = _download("gsm8k-train", args.cache)
        gsm_rows = math_prompt_rows(raw, rev)
    ife_ok = [r for r in ife_rows if checkable(r)]
    ife_pick, d1 = pick(ife_ok, args.n_if, args.seed, index)
    gsm_pick, d2 = pick(gsm_rows, args.n_math, args.seed, index)
    rows = ife_pick + gsm_pick
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"if_rows": len(ife_rows), "if_checkable": len(ife_ok), "if_kept": len(ife_pick),
             "math_kept": len(gsm_pick), "contaminated_dropped": d1 + d2}  # fmt: skip
    print(json.dumps(stats))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    prompts = [json.loads(x) for x in args.prompts.read_text().split("\n") if x.strip()]
    done = set()
    if args.out.exists():
        done = {json.loads(x)["id"] for x in args.out.read_text().split("\n") if x.strip()}
    todo = [p for p in prompts if p["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)

    def one(p: dict) -> dict:
        try:
            ans = chat(args.base_url, args.model, p["prompt"])
            return {**p, "answer": ans, "error": None}
        except Exception as e:  # noqa: BLE001 (kept per row; a rerun retries it)
            return {**p, "answer": None, "error": str(e)[:200]}

    with open(args.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        for k, row in enumerate(pool.map(one, todo), 1):
            if row["error"]:
                print(f"error {row['id']}: {row['error']}", flush=True)
                continue  # not written, so --resume (a rerun) tries it again
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if k % 50 == 0:
                print(f"{k}/{len(todo)}", flush=True)
    return 0


def cmd_filter(args: argparse.Namespace) -> int:
    rows = [json.loads(x) for x in args.answers.read_text().split("\n") if x.strip()]
    kept = [to_sft_row(r, r["answer"]) for r in rows if passes(r, r.get("answer"))]
    with open(args.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in rows:
        s = r["source"]
        ok = passes(r, r.get("answer"))
        by.setdefault(s, [0, 0])
        by[s][0] += ok
        by[s][1] += 1
    print(json.dumps({"kept": len(kept), "by_source": {s: f"{a}/{b}" for s, (a, b) in by.items()}}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--index", type=Path, default=None, help="contamination index (required)")
    p.add_argument("--no-index", action="store_true", help="fixture dry runs only")
    p.add_argument("--fixtures", type=Path, nargs=2, default=None, help="IF and GSM8K JSONL")
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "halo-l15")
    p.add_argument("--n-if", type=int, default=900)
    p.add_argument("--n-math", type=int, default=450)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    g = sub.add_parser("generate")
    g.add_argument("--prompts", type=Path, required=True)
    g.add_argument("--base-url", required=True)
    g.add_argument("--model", default=MODEL)
    g.add_argument("--workers", type=int, default=1)
    g.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("filter")
    f.add_argument("--answers", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    return {"prompts": cmd_prompts, "generate": cmd_generate, "filter": cmd_filter}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
