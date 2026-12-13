"""Over-abstaining on a found note (issue #75): the search held the answer, the reply abstained.

For each answerable, code-scored probe (no expected abstention, not judge-only) the probe's
conversation is "found" when every `must_include` group has a value inside some `memory_search`
result of that conversation, and "abstained" when its FINAL line abstains (`scoring.parse_final`).

    found_update_abstain_rate = abstained / found, over update probes (also reported for recall,
                                and for both together)

Judge-only probes (ConvoMem items, a free-text reference answer) are left out: whether a note
"holds" a free-text answer is the judge's call, not a string match. Also used by the SFT v3 build
to drop teacher rows that abstain on a found note, and by the optional GRPO reward
term `found_abstain` (off by default).

    python -m memory_agent.overabstain --data episodes_test.jsonl --runs RUN/episodes.jsonl ...
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

from memory_agent.schema import Check, Episode, load_episodes
from memory_agent.scoring import parse_final
from memory_agent.text import contains

CATEGORIES = ("update", "recall")


def search_results(conversation: list[dict]) -> list[str]:
    """Every memory_search result text in one conversation."""
    names: dict[str, str] = {}
    for m in conversation:
        for call in m.get("tool_calls") or []:
            if isinstance(call, dict):
                names[call.get("id", "")] = call.get("function", {}).get("name", "")
    out = []
    for m in conversation:
        if m.get("role") != "tool":
            continue
        name = m.get("name") or names.get(m.get("tool_call_id", ""), "")
        if name == "memory_search":
            out.append(m.get("content") or "")
    return out


def answerable(check: Check) -> bool:
    return check.abstain is None and not check.judge_only and bool(check.must_include)


def found(check: Check, results: Iterable[str]) -> bool:
    """Every must_include group has a value in one of the search results."""
    text = "\n".join(results)
    return bool(text) and all(any(contains(text, v) for v in group) for group in check.must_include)


def final_reply(conversation: list[dict]) -> str:
    for m in reversed(conversation):
        if m.get("role") == "assistant" and (m.get("content") or "").strip():
            return m["content"]
    return ""


def found_and_abstained(check: Check, conversation: list[dict]) -> tuple[bool, bool]:
    """(the note was found, the reply abstained) for one answerable probe conversation."""
    hit = found(check, search_results(conversation))
    return hit, hit and parse_final(final_reply(conversation)).abstained


def run_cases(episode: Episode, run: dict) -> list[dict]:
    """One case per answerable probe of `run` (an episodes.jsonl row)."""
    probes = {p.id: p for p in episode.probes}
    results = run.get("results", [])
    first = len(run["conversations"]) - len(results)
    cases = []
    for i, r in enumerate(results):
        probe = probes.get(r["probe_id"])
        if probe is None or not answerable(probe.check):
            continue
        hit, abst = found_and_abstained(probe.check, run["conversations"][first + i])
        cases.append({"probe_id": probe.id, "category": probe.category, "found": hit,
                      "abstained": abst})  # fmt: skip
    return cases


def rate(cases: list[dict], categories: Iterable[str] = CATEGORIES) -> dict:
    cats = set(categories)
    hits = [c for c in cases if c["category"] in cats and c["found"]]
    abst = sum(c["abstained"] for c in hits)
    return {"found": len(hits), "abstained": abst,
            "rate": round(abst / len(hits), 4) if hits else None}  # fmt: skip


def summarize(cases: list[dict]) -> dict:
    """The eval summary block: found_update_abstain_rate first, then the breakdown."""
    upd = rate(cases, ["update"])
    return {
        "found_update_abstain_rate": upd["rate"],
        "update": upd,
        "recall": rate(cases, ["recall"]),
        "update+recall": rate(cases),
    }


def from_runs(episodes: dict[str, Episode], runs: Iterable[dict]) -> dict:
    cases = []
    for run in runs:
        ep = episodes.get(run["episode_id"])
        if ep is not None:
            cases += run_cases(ep, run)
    return summarize(cases)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="the episodes the runs were scored on")
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="eval.py episodes.jsonl")
    args = ap.parse_args(argv)
    episodes = {e.id: e for e in load_episodes(args.data)}
    out = {}
    for path in args.runs:
        with open(path, encoding="utf-8") as f:
            out[str(path)] = from_runs(episodes, (json.loads(x) for x in f if x.strip()))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
