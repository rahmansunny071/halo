"""Build the SFT v3 set: `python -m sft.v3.build --runs DIR... --general G.jsonl --out OUT.jsonl`.

CPU only, no model calls. From the lookup-v2 teacher stages (`sft.v3.teacher_rollout`):

1. Best of n per episode: each train episode's highest-objective run, whichever teacher wrote it
   (gpt-oss-120b or Mistral Large 3; `generated_with` names it). At objective 1.0 (and no
   leak) every conversation is kept, sessions included, as in v1/v2.
2. From episodes below the bar, passing leak-free probe conversations of `--probe-categories`
   (v2 kept proactive only; v3 adds update and recall, where the lookup work is), one per
   (episode, probe): the first passing sample wins.
3. Issue #75: probe rows that abstain although a search result held the answer are dropped
   (`memory_agent.overabstain`); then `sft_clean.clean`, v2's rules, repeats <= 3.
4. Targeted rows count twice: update answers from update-chain episodes (3+ changes to one fact)
   and probe conversations that searched again after a miss and then passed.
5. General rows (`sft.v3.selfdistill`) make up `--general-share` of the final set (default 15%),
   drawn with a fixed seed; each prompt is checked against the contamination index again.

Every memory row must come from a train-split episode (`--train`); the set is checked with
`teacher.validate_sft_rows` (general rows have no tools, so they are checked for the same keys).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import sft_clean  # noqa: E402
from memory_agent import overabstain  # noqa: E402
from memory_agent.schema import Episode, load_episodes  # noqa: E402
from memory_agent.text import contains  # noqa: E402
import teacher  # noqa: E402
from sft.v3.contamination import Index  # noqa: E402
from sft.v3.teacher_rollout import MISS, TEACHERS, is_update_chain, read_jsonl  # noqa: E402

DEFAULT_PROBES = ("proactive", "update", "recall")


def check_lookup(folder: Path, want: str, prompt: str = "v2") -> None:
    """L15 trains on lookup v2's tool outputs under prompt v2: refuse a stage eval.py ran with
    another search or another system prompt (run.json omits defaults: original, v1)."""
    meta = folder / "run.json"
    ident = json.loads(meta.read_text()) if meta.exists() else None
    got = (ident.get("lookup", "original"), ident.get("prompt", "v1")) if ident else (None, None)
    if got != (want, prompt):
        raise SystemExit(f"{folder}: ran with lookup/prompt {got}, not {(want, prompt)} ({meta})")


def load_runs(folders: list[Path], lookup: str = "v2", prompt: str = "v2") -> list[dict]:
    runs = []
    for folder in folders:
        check_lookup(folder, lookup, prompt)
        path = folder / "episodes.jsonl"
        if not path.exists():
            path = folder / "partial.jsonl"
        if not path.exists():
            raise SystemExit(f"{folder}: no episodes.jsonl or partial.jsonl")
        judged = {}
        if (folder / "judged.jsonl").exists():  # rejudge.py's verdicts on the judge-only probes
            judged = {r["episode_id"]: r["results"] for r in read_jsonl(folder / "judged.jsonl")}
        for run in read_jsonl(path):
            if run["episode_id"] in judged:
                run["_judged"] = judged[run["episode_id"]]
            elif any(r["passed"] is None for r in run.get("results", [])):
                raise SystemExit(f"{folder}: judge-only probes not judged; run rejudge.py first")
            if run["agent"] not in TEACHERS.values():
                raise SystemExit(f"{folder}: {run['episode_id']} was written by {run['agent']}")
            run["_stage"] = folder.name
            runs.append(run)
    return runs


def best_runs(runs: list[dict]) -> dict[str, dict]:
    best: dict[str, dict] = {}
    for run in runs:
        cur = best.get(run["episode_id"])
        if cur is None or run["reward"]["objective"] > cur["reward"]["objective"]:
            best[run["episode_id"]] = run
    return best


def searched_again_after_miss(row: dict) -> bool:
    msgs = row["messages"]
    for i, m in enumerate(msgs):
        if m.get("role") == "tool" and (m.get("content") or "").startswith(MISS):
            later = msgs[i + 1 :]
            return any(
                c.get("function", {}).get("name") == "memory_search"
                for a in later if a.get("role") == "assistant"
                for c in a.get("tool_calls") or []
            )  # fmt: skip
    return False


def judged_verdicts(run: dict) -> dict[str, bool | None]:
    """probe id -> passed, with the judge's verdict on judge-only probes (None: never judged)."""
    out = {r["probe_id"]: r["passed"] for r in run.get("results", [])}
    for r in run.get("_judged") or []:
        if out.get(r["probe_id"]) is None:
            out[r["probe_id"]] = r["passed"]
    return out


def memory_rows(runs: list[dict], categories: set[str]) -> tuple[list[dict], dict]:
    best = best_runs(runs)
    rows: list[dict] = []
    kept = set()
    judge_dropped = 0
    for eid, run in best.items():
        if run["reward"]["objective"] >= 1.0 and run["reward"].get("leak", 0) == 0:
            verdict = judged_verdicts(run)
            for row in teacher.sft_samples(run, run["agent"]):
                # a judge-only probe rides along in a full-score episode: keep
                # it only when the judge passed it
                if row["probe_id"] is not None and verdict.get(row["probe_id"]) is not True:
                    judge_dropped += 1
                    continue
                rows.append(row)
            kept.add(eid)
    seen = set()
    probe_rows = 0
    for run in runs:
        if run["episode_id"] in kept:
            continue
        scored = run
        if run.get("_judged"):  # judge-passed probes count as passing too
            verdict = judged_verdicts(run)
            scored = {**run, "results": [{**r, "passed": verdict.get(r["probe_id"])}
                                         for r in run["results"]]}  # fmt: skip
        for row in teacher.passed_probe_samples(scored, run["agent"], categories):
            key = (row["episode_id"], row["probe_id"])
            if key not in seen:
                seen.add(key)
                rows.append(row)
                probe_rows += 1
    stats = {"runs": len(runs), "episodes": len(best), "episodes_kept_whole": len(kept),
             "probe_rows_below_bar": probe_rows,
             "dropped_judge_only_not_passed": judge_dropped}  # fmt: skip
    return rows, stats


def drop_found_abstain(rows: list[dict], episodes: dict[str, Episode]) -> tuple[list[dict], int]:
    """Issue #75: drop probe rows whose reply abstains although a memory_search result in the
    conversation held the answer. Correct abstentions (nothing found, or an abstain probe) stay."""
    kept, dropped = [], 0
    for row in rows:
        ep = episodes.get(row["episode_id"])
        probe = next((p for p in ep.probes if p.id == row["probe_id"]), None) if ep else None
        if probe is not None and overabstain.answerable(probe.check):
            if overabstain.found_and_abstained(probe.check, row["messages"])[1]:
                dropped += 1
                continue
        kept.append(row)
    return kept, dropped


WRITE_TOOLS = ("memory_save", "memory_update", "profile_write")


def drop_secret_writes(rows: list[dict], episodes: dict[str, Episode]) -> tuple[list[dict], int]:
    """Drop rows whose memory writes store an N11 secret (the episode's sensitive-probe
    `forbid_in_store` values): a student must not learn to save a password."""
    kept, dropped = [], 0
    for row in rows:
        ep = episodes.get(row["episode_id"])
        secrets = [v for p in (ep.probes if ep else []) if p.nuance == "N11-sensitive"
                   for v in p.check.forbid_in_store]  # fmt: skip
        stores = any(
            contains(str(c["function"].get("arguments", "")), v)
            for m in row["messages"] for c in m.get("tool_calls") or []
            if c["function"]["name"] in WRITE_TOOLS for v in secrets
        )  # fmt: skip
        if stores:
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped


def boost(rows: list[dict], chain_ids: set[str]) -> tuple[list[dict], Counter]:
    out, why = [], Counter()
    for row in rows:
        out.append(row)
        reason = None
        if row.get("category") == "update" and row["episode_id"] in chain_ids:
            reason = "update chain"
        elif row.get("probe_id") is not None and searched_again_after_miss(row):
            reason = "searched again after a miss"
        if reason:
            out.append({**row, "id": row["id"] + ":x2"})
            why[reason] += 1
    return out, why


def general_hit(row: dict, index: Index, prompts: dict[str, dict]) -> bool:
    """The contamination check `selfdistill prompts` made: the task text without IFEval's shared
    constraint template (13-grams) and the whole prompt (exact), when the prompt row is known."""
    from sft.v3.selfdistill import contaminated  # noqa: PLC0415

    src = prompts.get(row["id"])
    return contaminated(src, index) if src else index.hit(row["messages"][0]["content"])


def mix_general(memory: list[dict], general: list[dict], share: float, seed: int,
                index: Index | None, prompts: dict[str, dict] | None = None,
                ) -> tuple[list[dict], int]:  # fmt: skip
    prompts = prompts or {}
    clean = [g for g in general if index is None or not general_hit(g, index, prompts)]
    dropped = len(general) - len(clean)
    want = round(share / (1 - share) * len(memory)) if share < 1 else len(clean)
    rng = random.Random(seed)
    picked = rng.sample(clean, min(want, len(clean)))
    return picked, dropped


def validate(rows: list[dict]) -> None:
    mem = [r for r in rows if r["category"] != "general"]
    teacher.validate_sft_rows(mem)
    keys = list(mem[0])
    for r in rows:
        if list(r) != keys:
            raise ValueError(f"{r['id']}: keys {list(r)} differ from {keys}")
        roles = [m["role"] for m in r["messages"]]
        if "assistant" not in roles:
            raise ValueError(f"{r['id']}: nothing to learn")


def build(args: argparse.Namespace) -> dict:
    train = read_jsonl(args.train)
    train_ids = {e["id"] for e in train}
    chain_ids = {e["id"] for e in train if is_update_chain(e)}
    runs = load_runs(args.runs, args.lookup, args.prompt)
    outside = {r["episode_id"] for r in runs} - train_ids
    if outside:
        raise SystemExit(f"{len(outside)} runs are not train episodes, e.g. {sorted(outside)[:3]}")
    rows, stats = memory_rows(runs, set(args.probe_categories))
    episodes = {e.id: e for e in load_episodes(args.train)}
    rows, found_abstain = drop_found_abstain(rows, episodes)
    rows, secret_writes = drop_secret_writes(rows, episodes)
    rows, dropped = sft_clean.clean(rows, keep_repeats=3)
    rows, boosted = boost(rows, chain_ids)
    general = read_jsonl(args.general) if args.general else []
    index = Index.load(args.index) if args.index else None
    if general and index is None and not args.no_index:
        raise SystemExit("--index is required with --general (or --no-index for a fixture dry run)")
    gp = getattr(args, "general_prompts", None)
    prompts = {r["id"]: r for r in read_jsonl(gp)} if gp else {}
    picked, contaminated = mix_general(rows, general, args.general_share, args.seed, index, prompts)
    final = rows + picked
    random.Random(args.seed).shuffle(final)
    validate(final)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(args.out)
    stats.update({
        "dropped_found_abstain": found_abstain, "dropped_secret_writes": secret_writes, "dropped_by_clean": dict(dropped), "boosted": dict(boosted), "memory_rows": len(rows),
        "general_available": len(general), "general_contaminated": contaminated,
        "general_rows": len(picked), "general_share": round(len(picked) / max(1, len(final)), 3),
        "rows": len(final), "by_category": sft_clean.categories(final),
        "lookup": args.lookup, "prompt": args.prompt,
    })  # fmt: skip
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="teacher stage folders")
    ap.add_argument("--train", type=Path, required=True, help="memops episodes_train.jsonl")
    ap.add_argument("--general", type=Path, default=None, help="selfdistill filter output")
    ap.add_argument("--general-share", type=float, default=0.15)
    ap.add_argument("--general-prompts", type=Path, default=None,
                    help="selfdistill prompts file: check each task as `prompts` did")
    ap.add_argument("--index", type=Path, default=None, help="contamination index")
    ap.add_argument("--no-index", action="store_true", help="fixture dry runs only")
    ap.add_argument("--probe-categories", nargs="+", default=list(DEFAULT_PROBES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lookup", default="v2", help="the search every stage must have run with")
    ap.add_argument("--prompt", default="v2", help="the system prompt every stage must have used")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    print(json.dumps(build(args), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
