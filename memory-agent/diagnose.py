"""Memory funnel for finished runs: `python memory-agent/diagnose.py --runs <episodes.jsonl> ...`.

Reads what `eval.py --out` wrote and the episode files it ran on, and prints where memory breaks
per category: saved → searched → found → passed (see `memory_agent/diagnostics.py`). Calls no
model, so it runs on old runs too. Prints rates only; no values from the data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memory_agent.diagnostics import load_runs, summarize_funnel
from memory_agent.schema import load_episodes

HEADLINE = {
    "recall": ["saved", "no_search_when_saved", "search_miss_when_saved", "found_but_failed"],
    "update": ["saved", "no_search_when_saved", "search_miss_when_saved", "found_but_failed"],
    "abstain": ["searched", "abstained_without_search"],
    "proactive": ["constraint_saved", "constraint_pinned", "searched"],
}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs", type=Path, nargs="+", required=True, help="eval.py episodes.jsonl"
    )
    parser.add_argument(
        "--episodes", type=Path, nargs="+", required=True, help="the episode files the runs used"
    )
    parser.add_argument("--json", action="store_true", help="print the full summary as JSON")
    args = parser.parse_args(argv)
    episodes = {e.id: e for f in args.episodes for e in load_episodes(f)}
    out = {}
    for path in args.runs:
        summary = summarize_funnel(load_runs(path), episodes)
        out[str(path)] = summary
        if args.json:
            continue
        print(path.parent.name)
        for category, rates in summary.items():
            shown = [k for k in HEADLINE.get(category, []) if rates.get(k) is not None]
            hits = [k for k in rates if k.startswith("question_hit@")]
            cells = [f"{k}={100 * rates[k]:.0f}%" for k in [*shown, *hits]]
            print(f"  {category:<9} n={rates['probes']:<4} " + "  ".join(cells))
    if args.json:
        print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
