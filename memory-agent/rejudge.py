"""Judge the judge-only probes of a finished eval run from its saved replies (`rejudge.py`).

`eval.py --out` saves every probe's conversation, so the judge-only probes of a run made without
`--judge` (the v1.1 baselines) can be judged afterwards with no new call to the model under test,
only to the judge. Uses the same path as `eval.py --judge` (`judge.prejudge`, then the
decision-model judge on the FINAL text) and writes `summary_judged.json` beside the run:
the headline `memscore` with judged probes counted, and `memscore_code`, the code-only score.

Every judged result is saved to `judged.jsonl` beside the run (one line per episode: its results
after judging). A rerun reads it back and calls the judge only for episodes not in it, so a run is
judged once; seeds added later are separate runs with their own files.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import budget
from eval import judge_runs, judge_summary
from memory_agent.judge import ENDPOINTS, DecisionJudge, http_post
from memory_agent.schema import Episode, load_episodes
from memory_agent.scoring import ProbeResult, memscore


@dataclass
class SavedRun:
    """The parts of an `EpisodeRun` that judging needs, read back from `episodes.jsonl`."""

    episode_id: str
    results: list[ProbeResult]
    conversations: list[list[dict]]


def load_runs(path: Path) -> list[SavedRun]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [
        SavedRun(
            row["episode_id"], [ProbeResult(**r) for r in row["results"]], row["conversations"]
        )
        for row in rows
    ]


def load_judged(path: Path) -> dict[str, list[ProbeResult]]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {row["episode_id"]: [ProbeResult(**r) for r in row["results"]] for row in rows}


def rejudge(
    runs: list[SavedRun],
    episodes: dict[str, Episode],
    judge: DecisionJudge,
    workers: int = 1,
    saved: Path | None = None,
) -> dict:
    """Judge the runs' judge-only probes; with `saved`, reuse the judgments in it and append the new
    ones, so no episode is judged twice."""
    judged = load_judged(saved) if saved else {}
    todo = [run for run in runs if run.episode_id not in judged]
    new = judge_runs(judge, todo, episodes, workers) if todo else {}  # type: ignore[arg-type]
    if saved and new:
        with open(saved, "a", encoding="utf-8") as f:
            for episode_id, results in new.items():
                row = {"episode_id": episode_id, "results": [asdict(r) for r in results]}
                f.write(json.dumps(row) + "\n")
    judged = {**judged, **new}
    summary = judge_summary(runs, judged, judge.backend)  # type: ignore[arg-type]
    code = memscore([r for run in runs for r in run.results])
    return {
        "episodes": len(runs),
        **summary["with_judge"],
        "memscore_code": code["memscore"],
        "code": code,
        "judge": {**summary, "model": judge.model},
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="an eval.py --out folder")
    parser.add_argument("--data", type=Path, required=True, help="the episodes JSONL it ran on")
    parser.add_argument("--judge", choices=sorted(ENDPOINTS), default="openrouter")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-price-in", type=float, default=None)
    parser.add_argument("--judge-price-out", type=float, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    base_url, _, _, key_env = ENDPOINTS[args.judge]
    if args.judge == "openai" and (args.judge_price_in is None or args.judge_price_out is None):
        raise SystemExit("--judge openai: pass --judge-price-in and --judge-price-out")
    meter = budget.SpendMeter(
        budget.provider_for_url(base_url),
        args.judge_price_in or 0.0,
        args.judge_price_out or 0.0,
        purpose="judge",
    )
    judge = DecisionJudge(
        args.judge, http_post(base_url, os.environ[key_env]), args.judge_model, meter=meter
    )
    runs = load_runs(args.run / "episodes.jsonl")
    episodes = {e.id: e for e in load_episodes(args.data)}
    summary = rejudge(runs, episodes, judge, args.workers, saved=args.run / "judged.jsonl")
    (args.run / "summary_judged.json").write_text(json.dumps(summary, indent=1))
    j = summary["judge"]
    print(
        f"{args.run.name}: memscore {100 * summary['memscore']:.1f} (code-only "
        f"{100 * summary['memscore_code']:.1f}); {j['judged_probes']} judged, "
        f"{j['unjudged_probes']} unanswered; judge spend {meter.spent:.4f} total at provider"
    )
    return summary


if __name__ == "__main__":
    main()
