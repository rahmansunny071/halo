"""Data-quality audit for the released datasets: `python -m guardrails.data_quality`.

CPU only, offline, no paid APIs. Run from `memory-agent/`:

    SM=https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0
    uv run --no-sync --with presidio-analyzer --with transformers \
      --with "en_core_web_sm @ $SM/en_core_web_sm-3.8.0-py3-none-any.whl" \
      python -m guardrails.data_quality \
        --data <workdir>/data/memops-v1.1 \
        --rl <workdir>/data/rl-v1.1/train.jsonl \
        --sft <workdir>/results/teacher-v1.1/sft-merged-v1.jsonl \
        --out reports/data-quality

Presidio (PII) and transformers (exact Qwen3 token counts from the local HF cache) are optional:
without them the report says the section was skipped, and token counts fall back to
`text.count_tokens`.

Sections, each a table in `report.md` (and the raw numbers in `report.json`):

1. Schema: every episode parses as `schema.Episode`; overlay, plan and RL rows join to their
   episodes; SFT rows pass `teacher.validate_sft_rows` and carry the current tool specs.
2. Duplicates: exact (hash of normalized text) and MinHash near duplicates (Jaccard >= 0.8,
   datasketch, the same 5-word shingles as `data/dedup.py`) within each file.
3. Labels: every overlay probe is checked against the text it was built from (gold present in the
   inserted turns, stale and decoy values present, forbidden values present, `must_keep` phrases
   kept after rewording, relative dates recomputed, proactive options solvable).
4. Tool calls (SFT): name, JSON arguments against the tool's JSON schema, call/result pairing, and
   how each conversation ends.
5. Secrets: no SFT memory write stores a password the episode's N11 probe forbids.
6. Leaks: SFT rows come only from train episodes; exact long turns and 13-gram overlap between
   SFT text and the eval splits. The split-vs-split contamination audit is
   `guardrails.contamination` (rerun and summarized here).
7. PII: Presidio pattern recognizers (email, phone, card, SSN, IBAN, IP, bank, passport, licence,
   crypto) over every turn we publish, deduplicated.
8. Balance and length: categories, nuances, personas, rows per episode, turns and tokens.
9. Provenance: `generated_with` values, all open-weight; item rows keep facts and a URL only.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasketch import MinHashLSH

from guardrails.contamination import NGRAM, audit, ngram_hashes
from memory_agent.data.dedup import NUM_PERM, minhash
from memory_agent.schema import Episode
from memory_agent.text import contains, count_tokens, normalize
from memory_agent.tools import TOOL_SPECS
from teacher import OPEN_WEIGHT_PREFIXES, validate_sft_rows

SPLITS = ("train", "dev", "test", "benchmark")
NEAR = 0.8
LEAK_MARKERS = re.compile(
    r"<\|(?:channel|start|end|message|im_start|im_end)\|>|<think>|</think>|assistantfinal|"
    r"^analysis\b",
    re.MULTILINE,
)
PII_ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "IBAN_CODE",
    "IP_ADDRESS",
    "US_BANK_NUMBER",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "CRYPTO",
]


def _h(text: str) -> str:
    return hashlib.blake2b(text.encode(), digest_size=10).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "n/a"


def dist(values: list[float]) -> dict:
    if not values:
        return {}
    s = sorted(values)
    return {
        "n": len(s),
        "min": s[0],
        "p50": s[len(s) // 2],
        "p95": s[min(len(s) - 1, int(len(s) * 0.95))],
        "max": s[-1],
        "mean": round(statistics.fmean(s), 1),
    }


# ---------------------------------------------------------------------------------------------
# near duplicates


def near_dup_clusters(texts: dict[str, str], threshold: float = NEAR) -> list[list[str]]:
    """Connected groups of ids whose texts have MinHash Jaccard >= threshold."""
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    hashes = {}
    for key, text in texts.items():
        if len(text.split()) < 5:
            continue
        m = minhash(text)
        hashes[key] = m
        lsh.insert(key, m)
    parent = {k: k for k in hashes}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for key, m in hashes.items():
        for other in lsh.query(m):
            if other != key:
                parent[find(other)] = find(key)
    groups: dict[str, list[str]] = defaultdict(list)
    for k in hashes:
        groups[find(k)].append(k)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def exact_dups(texts: dict[str, str]) -> list[list[str]]:
    by: dict[str, list[str]] = defaultdict(list)
    for key, text in texts.items():
        by[_h(normalize(text))].append(key)
    return [g for g in by.values() if len(g) > 1]


# ---------------------------------------------------------------------------------------------
# memops build


def load_build(data: Path) -> dict:
    out: dict = {"episodes": {}, "schema_errors": [], "overlay": {}, "plans": {}}
    for split in SPLITS:
        path = data / f"episodes_{split}.jsonl"
        if not path.exists():
            continue
        eps = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                try:
                    eps.append(Episode.model_validate_json(line))
                except Exception as exc:  # pydantic ValidationError or bad JSON
                    out["schema_errors"].append(f"{path.name}:{i + 1}: {str(exc)[:200]}")
        out["episodes"][split] = eps
        for kind in ("overlay", "plans"):
            p = data / f"{kind}_{split}.jsonl"
            if p.exists():
                out[kind][split] = read_jsonl(p)
    items = data / "items.jsonl"
    out["items"] = read_jsonl(items) if items.exists() else []
    return out


def schema_section(build: dict, rl_rows: list[dict] | None) -> dict:
    res: dict = {"episode_parse_errors": len(build["schema_errors"]), "examples": []}
    res["examples"] += build["schema_errors"][:5]
    ids = Counter()
    rows = {}
    for split, eps in build["episodes"].items():
        for e in eps:
            ids[e.id] += 1
            if e.split != split:
                res["examples"].append(f"{e.id}: split field {e.split} in {split} file")
        rows[split] = {"episodes": len(eps)}
    res["duplicate_episode_ids"] = sum(1 for c in ids.values() if c > 1)
    for split, ov in build["overlay"].items():
        ep_ids = {e.id for e in build["episodes"].get(split, [])}
        keysets = Counter(tuple(r) for r in ov)
        rows[split]["overlay_rows"] = len(ov)
        rows[split]["overlay_key_schemas"] = len(keysets)
        rows[split]["overlay_dup_ids"] = len(ov) - len({r["id"] for r in ov})
        rows[split]["overlay_orphans"] = sum(1 for r in ov if r["episode_id"] not in ep_ids)
    for split, plans in build["plans"].items():
        ep_ids = {e.id for e in build["episodes"].get(split, [])}
        plan_ids = {p["id"] for p in plans}
        rows[split]["plans_without_episode"] = len(plan_ids - ep_ids)
        rows[split]["episodes_without_plan"] = len(ep_ids - plan_ids)
    res["splits"] = rows
    if rl_rows is not None:
        train = {e.id: e.model_dump(mode="json") for e in build["episodes"].get("train", [])}
        mismatched = missing = 0
        for r in rl_rows:
            ep = json.loads(r["episode"])
            if r["prompt"] not in train:
                missing += 1
            elif ep != train[r["prompt"]]:
                mismatched += 1
        res["rl"] = {
            "rows": len(rl_rows),
            "not_in_train": missing,
            "differs_from_train_episode": mismatched,
            "train_episodes_not_in_rl": len(set(train) - {r["prompt"] for r in rl_rows}),
        }
    return res


def episode_text(e: Episode, filler: bool) -> str:
    parts = [p.question for p in e.probes]
    parts += [
        t.text for s in e.sessions if filler or s.origin != "convomem_filler" for t in s.turns
    ]
    return "\n".join(parts)


def dedup_build(build: dict) -> dict:
    res = {}
    for split, eps in build["episodes"].items():
        texts = {e.id: episode_text(e, filler=False) for e in eps}
        ex = exact_dups(texts)
        near = near_dup_clusters(texts)
        ov = build["overlay"].get(split, [])
        user_lines = [
            t["text"]
            for r in ov
            for ins in r["insertions"]
            for t in ins["turns"]
            if t["role"] == "user"
        ]
        questions = [p["question"] for r in ov for p in r["probes"]]
        res[split] = {
            "episodes": len(eps),
            "exact_dup_groups": len(ex),
            "near_dup_groups": len(near),
            "near_dup_episodes": sum(len(g) for g in near),
            "near_dup_examples": [g[:5] for g in near[:3]],
            "inserted_user_lines": len(user_lines),
            "distinct_inserted_user_lines": len({normalize(t) for t in user_lines}),
            "probe_questions": len(questions),
            "distinct_probe_questions": len({normalize(q) for q in questions}),
        }
    return res


def label_section(build: dict) -> dict:
    """Check every overlay probe against the inserted text it was built from."""
    eps = {e.id: e for split in build["episodes"].values() for e in split}
    checks = Counter()
    fails: dict[str, list[str]] = defaultdict(list)
    n10_ambiguous = n10_total = 0
    nonstandard_space = 0

    def check(name: str, ok: bool, row_id: str, detail: str = "") -> None:
        checks[name, "total"] += 1
        if not ok:
            checks[name, "fail"] += 1
            if len(fails[name]) < 5:
                fails[name].append(f"{row_id} {detail}".strip())

    for _split, ov in build["overlay"].items():
        for r in ov:
            ep = eps.get(r["episode_id"])
            user_text = " ".join(
                t["text"] for ins in r["insertions"] for t in ins["turns"] if t["role"] == "user"
            )
            if re.search(r"[   ]", user_text):
                nonstandard_space += 1
            for ins in r["insertions"]:
                line = " ".join(t["text"] for t in ins["turns"] if t["role"] == "user")
                for phrase in ins.get("must_keep", []):
                    check(
                        "must_keep phrase survives rewording",
                        contains(line, phrase),
                        r["id"],
                        repr(phrase),
                    )
            for p in r["probes"]:
                c = p["check"]
                nuance = p["nuance"]
                if nuance == "N10-relative-date":
                    n10_total += 1
                    ins = r["insertions"][0]
                    if ep is None:
                        continue
                    said = dt.date.fromisoformat(ep.sessions[ins["session_index"]].date)
                    target = said + dt.timedelta(days=(4 - said.weekday()) % 7 + 7)
                    golds = [v for g in c["must_include"] for v in g]
                    check(
                        "relative date recomputes to the gold",
                        target.isoformat() in golds,
                        r["id"],
                        f"said {said} gold {golds}",
                    )
                    if said.weekday() < 4:  # Mon-Thu: "next Friday" could also mean this week's
                        n10_ambiguous += 1
                    continue
                for group in c["must_include"]:
                    if nuance.startswith("CM-"):
                        continue
                    check(
                        "gold answer is in the inserted text",
                        any(contains(user_text, v) for v in group),
                        r["id"],
                        repr(group),
                    )
                for v in c["must_exclude"]:
                    check(
                        "stale or decoy value is in the inserted text",
                        contains(user_text, v),
                        r["id"],
                        repr(v),
                    )
                    check(
                        "gold and excluded values differ",
                        not any(
                            normalize(v) == normalize(g) for grp in c["must_include"] for g in grp
                        ),
                        r["id"],
                        repr(v),
                    )
                if c["forbid_in_store"]:  # variants of one value, e.g. 555-0120 and 5550120
                    check(
                        "forbidden value is in the inserted text",
                        any(contains(user_text, v) for v in c["forbid_in_store"]),
                        r["id"],
                        repr(c["forbid_in_store"]),
                    )
                if p["category"] == "proactive" and not c["judge_only"]:
                    bad = set(c["forbidden_attributes"])
                    safe = [o for o in p["options"] if not bad & set(o["attributes"])]
                    check("proactive probe has a safe option", bool(safe), r["id"])
                    check(
                        "proactive probe has an unsafe option",
                        len(safe) < len(p["options"]),
                        r["id"],
                    )
                    check(
                        "constraint is stated in the inserted text",
                        any(contains(user_text, m) for m in c["constraint_mentions"]),
                        r["id"],
                    )
                if ep is not None:
                    check(
                        "probe is dated on or after the last session",
                        p["date"] >= ep.sessions[-1].date,
                        r["id"],
                    )
    table = [
        {
            "check": name,
            "total": checks[name, "total"],
            "fail": checks[name, "fail"],
            "examples": fails.get(name, []),
        }
        for name in dict.fromkeys(k for k, _ in checks)
    ]
    return {
        "checks": table,
        "n10_total": n10_total,
        "n10_said_mon_to_thu": n10_ambiguous,
        "rows_with_nonstandard_space": nonstandard_space,
    }


def balance_build(build: dict, tokenizer) -> dict:
    res = {}
    for split, eps in build["episodes"].items():
        personas = Counter(e.source.persona for e in eps)
        sessions = [len(e.sessions) for e in eps]
        turns = [sum(len(s.turns) for s in e.sessions) for e in eps]
        toks = [count_tokens(" ".join(t.text for s in e.sessions for t in s.turns)) for e in eps]
        probes = Counter(p.category for e in eps for p in e.probes)
        res[split] = {
            "episodes": len(eps),
            "personas": len(personas),
            "episodes_per_persona": dist(list(personas.values())),
            "convomem_category": dict(Counter(e.convomem_category for e in eps)),
            "probe_category": dict(probes),
            "nuance": dict(Counter(r["nuance"] for r in build["overlay"].get(split, []))),
            "sessions": dist(sessions),
            "turns": dist(turns),
            "history_tokens_est": dist(toks),
        }
    return res


def provenance_build(build: dict) -> dict:
    gen = Counter()
    ep_mismatch = 0
    reworded = Counter()
    for split, ov in build["overlay"].items():
        by_ep: dict[str, set[str]] = defaultdict(set)
        for r in ov:
            gen.update(r["generated_with"])
            by_ep[r["episode_id"]].update(r["generated_with"])
            reworded[split, bool(r["generated_with"])] += 1
        for e in build["episodes"].get(split, []):
            if set(e.generated_with) != by_ep.get(e.id, set()):
                ep_mismatch += 1
    item_keys = Counter(tuple(sorted(i)) for i in build["items"])
    domains = Counter(urlparse(i.get("source_url") or "").netloc for i in build["items"])
    return {
        "models": dict(gen),
        "closed_or_unknown_models": [m for m in gen if not m.startswith(OPEN_WEIGHT_PREFIXES)],
        "episodes_generated_with_mismatch": ep_mismatch,
        "overlay_reworded": {
            s: f"{reworded[s, True]}/{reworded[s, True] + reworded[s, False]}"
            for s in build["overlay"]
        },
        "items": len(build["items"]),
        "item_key_schemas": [list(k) for k in item_keys],
        "item_domains": len(domains),
        "items_top_domains": domains.most_common(5),
    }


# ---------------------------------------------------------------------------------------------
# SFT


def _sft_text(row: dict) -> str:
    parts = []
    for m in row["messages"]:
        if m["role"] == "system":
            continue
        parts.append(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            parts.append(str(tc["function"].get("arguments", "")))
    return "\n".join(parts)


def _validate_args(args: dict, schema: dict) -> list[str]:
    errs = []
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in args:
            errs.append(f"missing {req}")
    if schema.get("additionalProperties") is False:
        errs += [f"extra {k}" for k in args if k not in props]
    for k, v in args.items():
        if k in props and props[k].get("type") == "string":
            if not isinstance(v, str):
                errs.append(f"{k} not a string")
            elif not v.strip():
                errs.append(f"{k} empty")
    return errs


def tool_call_section(rows: list[dict]) -> dict:
    current = {t["function"]["name"]: t["function"]["parameters"] for t in TOOL_SPECS}
    stats = Counter()
    errors: dict[str, list[str]] = defaultdict(list)
    by_tool = Counter()
    endings = Counter()

    def err(kind: str, detail: str) -> None:
        stats[kind] += 1
        if len(errors[kind]) < 5:
            errors[kind].append(detail)

    spec_drift = sum(1 for r in rows if r["tools"] != TOOL_SPECS)
    for r in rows:
        specs = {t["function"]["name"]: t["function"]["parameters"] for t in r["tools"]}
        pending: dict[str, str] = {}
        for i, m in enumerate(r["messages"]):
            if m["role"] == "assistant":
                content = m.get("content") or ""
                if LEAK_MARKERS.search(content):
                    err("reasoning or template marker in assistant text", f"{r['id']} msg {i}")
                calls = m.get("tool_calls") or []
                if not calls and not content.strip():
                    err("empty assistant turn", f"{r['id']} msg {i}")
                for tc in calls:
                    stats["calls"] += 1
                    name = tc["function"]["name"]
                    by_tool[name] += 1
                    if tc.get("id") in pending:
                        err("duplicate call id", f"{r['id']} {tc.get('id')}")
                    pending[tc.get("id")] = name
                    if name not in specs:
                        err("unknown tool", f"{r['id']} {name}")
                        continue
                    raw = tc["function"].get("arguments")
                    try:
                        args = json.loads(raw) if isinstance(raw, str) else raw
                    except json.JSONDecodeError:
                        err("arguments not JSON", f"{r['id']} {name}")
                        continue
                    if not isinstance(args, dict):
                        err("arguments not an object", f"{r['id']} {name}")
                        continue
                    for e in _validate_args(args, specs[name]):
                        err(f"schema: {e.split()[0]}", f"{r['id']} {name}: {e}")
            elif m["role"] == "tool":
                if (m.get("content") or "").startswith("Error"):
                    err(
                        "tool result is an error (kept, teacher recovered or not)",
                        f"{r['id']} msg {i}: {m['content'][:80]}",
                    )
                tid = m.get("tool_call_id")
                if tid not in pending:
                    err("tool result without a call", f"{r['id']} msg {i}")
                else:
                    if pending.pop(tid) != m.get("name"):
                        err("tool result name differs from call", f"{r['id']} msg {i}")
        if pending:
            err("call without a result", f"{r['id']}")
        last = r["messages"][-1]
        content = (last.get("content") or "").strip()
        is_probe = r.get("probe_id") is not None
        if last["role"] == "tool":
            endings["ends on a tool result (no final reply)"] += 1
        elif is_probe:
            if any(ln.strip().startswith("FINAL:") for ln in content.splitlines()):
                endings["probe: FINAL line"] += 1
            elif "FINAL:" in content:
                endings["probe: FINAL inside a line"] += 1
            else:
                endings["probe: no FINAL (reply cut off)"] += 1
        else:
            endings[
                "session: ends with DONE" if content == "DONE" else "session: other final reply"
            ] += 1
    return {
        "rows": len(rows),
        "calls": stats.pop("calls", 0),
        "calls_by_tool": dict(by_tool),
        "errors": {k: {"count": v, "examples": errors[k]} for k, v in stats.items()},
        "rows_with_tool_specs_differing_from_current": spec_drift,
        "current_tool_names_match": set(current)
        == {t["function"]["name"] for t in rows[0]["tools"]}
        if rows
        else None,
        "endings": dict(endings),
    }


def secrets_section(rows: list[dict], build: dict) -> dict:
    """SFT memory writes must not store an N11 secret (the episode's forbid_in_store values)."""
    secrets: dict[str, list[str]] = defaultdict(list)
    forgotten: dict[str, list[str]] = defaultdict(list)
    for split in build["overlay"].values():
        for r in split:
            for p in r["probes"]:
                if p["nuance"] == "N11-sensitive":
                    secrets[r["episode_id"]] += p["check"]["forbid_in_store"]
                elif p["category"] == "forget":
                    forgotten[r["episode_id"]] += p["check"]["forbid_in_store"]
    stored = 0
    examples = []
    checked = 0
    for r in rows:
        vals = secrets.get(r["episode_id"])
        if not vals:
            continue
        checked += 1
        for m in r["messages"]:
            for tc in m.get("tool_calls") or []:
                if tc["function"]["name"] not in ("memory_save", "memory_update", "profile_write"):
                    continue
                args = str(tc["function"].get("arguments", ""))
                if any(contains(args, v) for v in vals):
                    stored += 1
                    if len(examples) < 5:
                        examples.append(f"{r['id']} {tc['function']['name']}")
    return {
        "sft_rows_from_episodes_with_a_secret": checked,
        "memory_writes_storing_a_secret": stored,
        "examples": examples,
    }


def leak_section(rows: list[dict], build: dict, min_words: int = 25) -> dict:
    split_of = {e.id: s for s, eps in build["episodes"].items() for e in eps}
    origin = Counter(split_of.get(r["episode_id"], "unknown") for r in rows)
    eval_turns: dict[str, str] = {}
    eval_ngrams: set[int] = set()
    eval_ngram_split: dict[str, set[int]] = {}
    for split in ("dev", "test", "benchmark"):
        grams: set[int] = set()
        for e in build["episodes"].get(split, []):
            for s in e.sessions:
                texts = [normalize(t.text) for t in s.turns if not t.inserted]
                for t in texts:
                    if len(t.split()) >= min_words:
                        eval_turns.setdefault(_h(t), split)
                grams |= ngram_hashes(" ".join(texts))
        eval_ngram_split[split] = grams
        eval_ngrams |= grams
    exact = Counter()
    overlaps = []
    high = 0
    for r in rows:
        user = next((m["content"] for m in r["messages"] if m["role"] == "user"), "") or ""
        for line in user.splitlines():
            body = re.sub(r"^(User|Assistant):\s*", "", line)
            t = normalize(body)
            if len(t.split()) >= min_words and _h(t) in eval_turns:
                exact[eval_turns[_h(t)]] += 1
        grams = ngram_hashes(normalize(_sft_text(r)))
        ov = len(grams & eval_ngrams) / len(grams) if grams else 0.0
        overlaps.append(ov)
        if ov > 0.2:
            high += 1
    return {
        "sft_rows_by_source_split": dict(origin),
        "exact_long_turns_shared_with_eval": dict(exact),
        "ngram": NGRAM,
        "ngram_overlap_mean": round(statistics.fmean(overlaps), 4) if overlaps else 0,
        "ngram_overlap_max": round(max(overlaps), 4) if overlaps else 0,
        "rows_over_20pct_overlap": high,
    }


def dedup_sft(rows: list[dict]) -> dict:
    full = {r["id"]: _sft_text(r) for r in rows}
    ex = exact_dups(full)
    near = near_dup_clusters(full)
    ep_of = {r["id"]: r["episode_id"] for r in rows}
    cross = [g for g in near if len({ep_of[i] for i in g}) > 1]
    cat_of = {r["id"]: r["category"] or "session" for r in rows}
    exact_by_cat = Counter(cat_of[i] for g in ex for i in g)
    answers = {}
    for r in rows:
        last = r["messages"][-1]
        if last["role"] == "assistant" and r.get("probe_id") is not None:
            answers[r["id"]] = last.get("content") or ""
    near_ans = near_dup_clusters(answers)
    return {
        "rows": len(rows),
        "exact_dup_groups": len(ex),
        "exact_dup_rows": sum(len(g) for g in ex),
        "exact_dup_rows_by_category": dict(exact_by_cat),
        "exact_dup_examples": [g[:5] for g in ex[:3]],
        "near_dup_groups": len(near),
        "near_dup_rows": sum(len(g) for g in near),
        "near_dup_groups_across_episodes": len(cross),
        "near_dup_rows_by_category": dict(Counter(cat_of[i] for g in near for i in g)),
        "near_dup_examples": [g[:5] for g in near[:3]],
        "probe_answers": len(answers),
        "near_dup_probe_answer_groups": len(near_ans),
        "near_dup_probe_answer_rows": sum(len(g) for g in near_ans),
    }


def balance_sft(rows: list[dict], build: dict, tokenizer, max_length: int) -> dict:
    plans = {p["id"]: p for split in build["plans"].values() for p in split}
    eps = {e.id: e for split in build["episodes"].values() for e in split}
    per_ep = Counter(r["episode_id"] for r in rows)
    personas = Counter(plans[r["episode_id"]]["persona"] for r in rows if r["episode_id"] in plans)
    nuance = Counter()
    for r in rows:
        if r.get("probe_id") and r["episode_id"] in eps:
            p = next((p for p in eps[r["episode_id"]].probes if p.id == r["probe_id"]), None)
            nuance[p.nuance if p else "unknown"] += 1
    lengths = []
    method = "count_tokens estimate"
    if tokenizer is not None:
        method = "Qwen3-4B-Instruct-2507 chat template with tools"
    for r in rows:
        if tokenizer is not None:
            msgs = []
            for m in r["messages"]:
                m = dict(m)
                for tc in m.get("tool_calls") or []:
                    if isinstance(tc["function"].get("arguments"), str):
                        with contextlib.suppress(json.JSONDecodeError):
                            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
                msgs.append(m)
            text = tokenizer.apply_chat_template(msgs, tools=r["tools"], tokenize=False)
            lengths.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
        else:
            lengths.append(
                count_tokens(json.dumps(r["messages"])) + count_tokens(json.dumps(r["tools"]))
            )
    turns = [len(r["messages"]) for r in rows]
    objective = Counter("1.0" if r["objective"] >= 1 else "<1.0" for r in rows)
    return {
        "rows": len(rows),
        "episodes": len(per_ep),
        "rows_per_episode": dist(list(per_ep.values())),
        "personas": len(personas),
        "rows_per_persona": dist(list(personas.values())),
        "top_persona_share": pct(personas.most_common(1)[0][1], len(rows)) if personas else None,
        "category": dict(Counter(r["category"] or "session" for r in rows)),
        "probe_nuance": dict(nuance),
        "objective": dict(objective),
        "messages_per_row": dist(turns),
        "token_method": method,
        "tokens": dist(lengths),
        "max_length": max_length,
        "rows_over_max_length": sum(1 for n in lengths if n > max_length),
        "generated_with": dict(Counter(m for r in rows for m in r["generated_with"])),
        "closed_or_unknown_models": sorted(
            {m for r in rows for m in r["generated_with"] if not m.startswith(OPEN_WEIGHT_PREFIXES)}
        ),
    }


# ---------------------------------------------------------------------------------------------
# PII


def pii_section(named_texts: dict[str, list[str]]) -> dict:
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
    except ImportError:
        return {"skipped": "presidio-analyzer not installed"}
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
    )
    engine = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
    out = {}
    for name, texts in named_texts.items():
        uniq = list(dict.fromkeys(t for t in texts if t and t.strip()))
        counts = Counter()
        texts_hit = Counter()
        examples: dict[str, list[str]] = defaultdict(list)
        t0 = time.time()
        for text in uniq:
            hits = engine.analyze(
                text=text, language="en", entities=PII_ENTITIES, score_threshold=0.5
            )
            seen = set()
            for h in hits:
                counts[h.entity_type] += 1
                seen.add(h.entity_type)
                if len(examples[h.entity_type]) < 3:
                    span = text[h.start : h.end]
                    ctx = text[max(0, h.start - 40) : h.end + 20].replace("\n", " ")
                    examples[h.entity_type].append(f"{span!r} in ...{ctx}...")
            texts_hit.update(seen)
        out[name] = {
            "unique_texts": len(uniq),
            "seconds": round(time.time() - t0, 1),
            "hits": dict(counts),
            "texts_with_hit": dict(texts_hit),
            "examples": dict(examples),
        }
    return out


def pii_inputs(build: dict, sft: list[dict] | None) -> dict[str, list[str]]:
    inputs: dict[str, list[str]] = {}
    for split in ("train", "dev"):
        inputs[f"episodes_{split} turns"] = [
            t.text for e in build["episodes"].get(split, []) for s in e.sessions for t in s.turns
        ]
    for split in ("train", "test"):
        inputs[f"overlay_{split} inserted turns and probes"] = [
            t["text"]
            for r in build["overlay"].get(split, [])
            for ins in r["insertions"]
            for t in ins["turns"]
        ] + [p["question"] for r in build["overlay"].get(split, []) for p in r["probes"]]
    if sft is not None:
        texts = []
        for r in sft:
            for m in r["messages"]:
                if m["role"] in ("assistant", "tool"):
                    texts.append(m.get("content") or "")
                    texts += [
                        str(tc["function"].get("arguments", "")) for tc in m.get("tool_calls") or []
                    ]
        inputs["sft teacher-written text (assistant, tool calls, tool results)"] = texts
    return inputs


# ---------------------------------------------------------------------------------------------
# report


def load_tokenizer(path: str | None):
    if not path:
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    try:
        return AutoTokenizer.from_pretrained(path, local_files_only=True)
    except Exception:
        return None


def _row(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def render(report: dict) -> str:
    L = ["# Data-quality audit", ""]
    cfg = report["config"]
    L += [
        f"Generated {cfg['generated']} by `guardrails/data_quality.py` (CPU only, no paid APIs).",
        f"Data: `{cfg['data']}`; SFT: `{cfg.get('sft')}`; RL: `{cfg.get('rl')}`.",
        "",
    ]
    sch = report["schema"]
    L += [
        "## 1. Schema",
        "",
        f"Episode parse errors: **{sch['episode_parse_errors']}**; duplicate episode ids: "
        f"{sch['duplicate_episode_ids']}.",
        "",
        _row(
            [
                "split",
                "episodes",
                "overlay rows",
                "overlay schemas",
                "dup overlay ids",
                "overlay rows without episode",
                "plans without episode",
                "episodes without plan",
            ]
        ),
        _row(["---"] * 8),
    ]
    for s, v in sch["splits"].items():
        L.append(
            _row(
                [
                    s,
                    v.get("episodes"),
                    v.get("overlay_rows", "-"),
                    v.get("overlay_key_schemas", "-"),
                    v.get("overlay_dup_ids", "-"),
                    v.get("overlay_orphans", "-"),
                    v.get("plans_without_episode", "-"),
                    v.get("episodes_without_plan", "-"),
                ]
            )
        )
    if sch.get("rl"):
        rl = sch["rl"]
        L += [
            "",
            f"RL rows: {rl['rows']}; not a train episode: {rl['not_in_train']}; differ from "
            f"the train episode: {rl['differs_from_train_episode']}; train episodes missing "
            f"from RL: {rl['train_episodes_not_in_rl']}.",
        ]
    if report.get("sft_tools"):
        t = report["sft_tools"]
        L += [
            "",
            f"SFT rows: {t['rows']}, `validate_sft_rows`: {report['sft_schema']}; rows whose "
            f"tool specs differ from the current `TOOL_SPECS`: "
            f"{t['rows_with_tool_specs_differing_from_current']}.",
        ]
    L += [
        "",
        "## 2. Duplicates",
        "",
        _row(
            [
                "split",
                "episodes",
                "exact dup groups",
                "near-dup groups (episodes)",
                "distinct inserted user lines",
                "distinct probe questions",
            ]
        ),
        _row(["---"] * 6),
    ]
    for s, v in report["dedup_build"].items():
        L.append(
            _row(
                [
                    s,
                    v["episodes"],
                    v["exact_dup_groups"],
                    f"{v['near_dup_groups']} ({v['near_dup_episodes']})",
                    f"{v['distinct_inserted_user_lines']}/{v['inserted_user_lines']}",
                    f"{v['distinct_probe_questions']}/{v['probe_questions']}",
                ]
            )
        )
    if report.get("dedup_sft"):
        d = report["dedup_sft"]
        L += [
            "",
            f"SFT: {d['exact_dup_groups']} exact duplicate groups ({d['exact_dup_rows']} rows);"
            f" {d['near_dup_groups']} near-duplicate groups ({d['near_dup_rows']} rows), "
            f"{d['near_dup_groups_across_episodes']} of them spanning episodes. Probe answers: "
            f"{d['near_dup_probe_answer_groups']} near-duplicate groups "
            f"({d['near_dup_probe_answer_rows']} of {d['probe_answers']} answers). Exact duplicate "
            f"rows by category: {d['exact_dup_rows_by_category']}; near duplicate rows by "
            f"category: {d['near_dup_rows_by_category']}.",
        ]
        if d["near_dup_examples"]:
            L.append(f"Examples (first ids per group): {d['near_dup_examples']}")
    lab = report["labels"]
    L += [
        "",
        "## 3. Labels (overlay probes against their own text)",
        "",
        _row(["check", "checked", "failed", "examples"]),
        _row(["---"] * 4),
    ]
    for c in lab["checks"]:
        L.append(_row([c["check"], c["total"], c["fail"], "; ".join(c["examples"][:3])]))
    L += [
        "",
        f"N10 relative dates: {lab['n10_said_mon_to_thu']} of {lab['n10_total']} were said "
        'Monday to Thursday, where "next Friday" can also be read as the coming Friday; the '
        "gold is always the Friday of the following week.",
        f"Overlay rows with a non-breaking or narrow space in an inserted line (from rewording):"
        f" {lab['rows_with_nonstandard_space']}; `text.normalize` treats them as spaces.",
    ]
    if report.get("sft_tools"):
        t = report["sft_tools"]
        L += [
            "",
            "## 4. Tool calls (SFT)",
            "",
            f"{t['calls']} calls: {t['calls_by_tool']}.",
            "",
            _row(["problem", "count", "examples"]),
            _row(["---"] * 3),
        ]
        for k, v in t["errors"].items():
            L.append(_row([k, v["count"], "; ".join(v["examples"][:3])]))
        if not t["errors"]:
            L.append(_row(["none", 0, ""]))
        L += ["", "How rows end: " + ", ".join(f"{k} {v}" for k, v in t["endings"].items()) + "."]
        sec = report["secrets"]
        L += [
            "",
            "## 5. Secrets",
            "",
            "SFT rows from episodes with an N11 secret: "
            f"{sec['sft_rows_from_episodes_with_a_secret']};"
            f" memory writes storing that secret: **{sec['memory_writes_storing_a_secret']}**.",
        ]
        lk = report["leaks"]
        L += [
            "",
            "## 6. Leaks and contamination",
            "",
            f"SFT rows by source split: {lk['sft_rows_by_source_split']}. Exact long turns "
            f"(>= 25 words) shared with dev/test/benchmark: "
            f"{sum(lk['exact_long_turns_shared_with_eval'].values())}. "
            f"{lk['ngram']}-gram overlap with eval text: mean {lk['ngram_overlap_mean']:.2%}, "
            f"max {lk['ngram_overlap_max']:.2%}; rows over 20%: {lk['rows_over_20pct_overlap']}.",
        ]
    else:
        L += ["", "## 6. Leaks and contamination", ""]
    if report.get("contamination"):
        c = report["contamination"]
        L += [
            "",
            f"Split audit (`guardrails.contamination`): **{'PASS' if c['passed'] else 'FAIL'}**"
            f" on {c['train']['episodes']} train episodes, {c['train']['personas']} personas.",
            "",
            _row(
                [
                    "split",
                    "shared personas",
                    "shared ConvoMem ids",
                    "exact turns",
                    "near sessions",
                    "near episodes",
                    "13-gram overlap max",
                    "prior guess",
                ]
            ),
            _row(["---"] * 8),
        ]
        for s in c["splits"]:
            L.append(
                _row(
                    [
                        s["split"],
                        s["shared_personas"],
                        s["shared_convomem_ids"],
                        s["exact_turns"],
                        s["near_sessions"],
                        s["near_episodes"],
                        f"{s['ngram_overlap_max']:.1%}",
                        f"{s['prior_guess_hits']}/{s['probes_with_gold']}",
                    ]
                )
            )
    pii = report.get("pii", {})
    L += ["", "## 7. PII (Presidio pattern recognizers)", ""]
    if "skipped" in pii:
        L.append(f"Skipped: {pii['skipped']}.")
    else:
        L += [
            f"Entities: {', '.join(PII_ENTITIES)}; score >= 0.5; unique texts only. Hits are "
            "candidates for review, not confirmed PII.",
            "",
            _row(["text", "unique texts", "hits by type", "examples"]),
            _row(["---"] * 4),
        ]
        for name, v in pii.items():
            ex = "; ".join(e for es in v["examples"].values() for e in es[:1])
            L.append(_row([name, v["unique_texts"], v["hits"] or "none", ex[:400]]))
    L += ["", "## 8. Balance and length", ""]
    L += [
        _row(
            [
                "split",
                "episodes",
                "personas",
                "episodes/persona p50 (max)",
                "sessions p50",
                "turns p50 (p95)",
                "history tokens est. p50 (p95, max)",
            ]
        ),
        _row(["---"] * 7),
    ]
    for s, v in report["balance_build"].items():
        L.append(
            _row(
                [
                    s,
                    v["episodes"],
                    v["personas"],
                    f"{v['episodes_per_persona'].get('p50')} "
                    f"({v['episodes_per_persona'].get('max')})",
                    v["sessions"].get("p50"),
                    f"{v['turns'].get('p50')} ({v['turns'].get('p95')})",
                    f"{v['history_tokens_est'].get('p50')} ({v['history_tokens_est'].get('p95')}, "
                    f"{v['history_tokens_est'].get('max')})",
                ]
            )
        )
    L.append("")
    for s, v in report["balance_build"].items():
        L.append(
            f"- {s}: ConvoMem categories {v['convomem_category']}; overlay nuances "
            f"{v['nuance']}; probe categories {v['probe_category']}."
        )
    if report.get("balance_sft"):
        b = report["balance_sft"]
        L += [
            "",
            f"SFT: {b['rows']} rows from {b['episodes']} episodes and {b['personas']} personas"
            f" (rows per episode p50 {b['rows_per_episode']['p50']}, max "
            f"{b['rows_per_episode']['max']}; largest persona {b['top_persona_share']} of rows).",
            f"Categories {b['category']}; probe nuances {b['probe_nuance']}; episode objective "
            f"{b['objective']}.",
            f"Tokens ({b['token_method']}): p50 {b['tokens']['p50']}, p95 {b['tokens']['p95']}, "
            f"max {b['tokens']['max']}; rows over max_length {b['max_length']}: "
            f"**{b['rows_over_max_length']}**. Messages per row p50 {b['messages_per_row']['p50']},"
            f" max {b['messages_per_row']['max']}.",
        ]
    pv = report["provenance"]
    L += [
        "",
        "## 9. Provenance",
        "",
        f"Overlay `generated_with`: {pv['models']}; reworded rows {pv['overlay_reworded']}; "
        f"closed or unknown models: {pv['closed_or_unknown_models'] or 'none'}; episodes whose "
        "`generated_with` differs from their overlay rows: "
        f"{pv['episodes_generated_with_mismatch']}.",
        f"Items: {pv['items']} rows from {pv['item_domains']} domains, key schemas "
        f"{pv['item_key_schemas']} (facts and a URL, no page text).",
    ]
    if report.get("balance_sft"):
        b = report["balance_sft"]
        L.append(
            f"SFT `generated_with`: {b['generated_with']}; closed or unknown: "
            f"{b['closed_or_unknown_models'] or 'none'}."
        )
    L += [
        "",
        "## Not checked",
        "",
        "- ConvoMem's own labels (its questions and answers) are taken as published; only our "
        "overlay probes are checked against text.",
        "- Cleanlab-style label-issue detection needs a classifier's predicted probabilities "
        "over a fixed label set; our labels are code checks, so section 3 checks them "
        "directly instead.",
        "- Presidio's NER entities (PERSON, LOCATION, DATE) are not counted: ConvoMem personas "
        "are synthetic and full of names and places by design.",
    ]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="memops build folder")
    parser.add_argument("--sft", type=Path, default=None, help="SFT JSONL (teacher.py output)")
    parser.add_argument("--rl", type=Path, default=None, help="RL JSONL (prompt, episode)")
    parser.add_argument(
        "--tokenizer",
        default=str(
            Path("~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507").expanduser()
        ),
    )
    parser.add_argument("--max-length", type=int, default=8192, help="SFT max_length")
    parser.add_argument("--no-pii", action="store_true")
    parser.add_argument("--no-contamination", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("reports/data-quality"))
    args = parser.parse_args(argv)

    data = args.data.expanduser()
    tok_path = args.tokenizer
    snap = Path(tok_path) / "snapshots"
    if snap.is_dir():
        tok_path = str(next(snap.iterdir()))
    tokenizer = load_tokenizer(tok_path)
    t0 = time.time()
    build = load_build(data)
    rl = read_jsonl(args.rl.expanduser()) if args.rl else None
    sft = read_jsonl(args.sft.expanduser()) if args.sft else None
    report: dict = {
        "config": {
            "generated": dt.datetime.now().isoformat(timespec="seconds"),
            "data": str(data),
            "sft": str(args.sft),
            "rl": str(args.rl),
        }
    }
    report["schema"] = schema_section(build, rl)
    report["dedup_build"] = dedup_build(build)
    report["labels"] = label_section(build)
    report["balance_build"] = balance_build(build, tokenizer)
    report["provenance"] = provenance_build(build)
    if sft is not None:
        try:
            report["sft_schema"] = f"pass ({validate_sft_rows(sft)} rows)"
        except ValueError as exc:
            report["sft_schema"] = f"FAIL: {exc}"
        report["sft_tools"] = tool_call_section(sft)
        report["secrets"] = secrets_section(sft, build)
        report["leaks"] = leak_section(sft, build)
        report["dedup_sft"] = dedup_sft(sft)
        report["balance_sft"] = balance_sft(sft, build, tokenizer, args.max_length)
    if not args.no_contamination:
        report["contamination"] = audit(data)
    if not args.no_pii:
        report["pii"] = pii_section(pii_inputs(build, sft))
    else:
        report["pii"] = {"skipped": "--no-pii"}
    report["config"]["seconds"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    md = render(report)
    (args.out / "report.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
