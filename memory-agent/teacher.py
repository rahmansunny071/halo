"""Rejection-sample teacher trajectories into SFT data: `python memory-agent/teacher.py`.

Reads the `episodes.jsonl` that `eval.py --out` writes for an open-weight teacher (gpt-oss-120b on
Nebius, run on the train split with `--purpose teacher`), keeps the episodes that clear the bar
(objective at least `--min-objective`, no leak), and writes each kept conversation as one SFT
sample: the messages, the tool specs, and where it came from. `--probe-categories proactive` also
keeps, from episodes below the bar, each probe conversation of those categories that passed by code
with no leak (one sample per probe; the episode's session conversations are left out). A run made
with `eval.py --teacher-hint` is fine: its trajectories keep the plain system prompt.

Every row has the same keys (`probe_id` and `category` are None on session conversations), because
the Hugging Face JSON loader needs one schema; `validate_sft_rows` checks that, and that every row
is a trainable conversation, before the file appears at `--out`. Also load it with the trainer's
loader before handing it over:
`uv run --no-project --with datasets python -c "import datasets, sys;
datasets.load_dataset('json', data_files=sys.argv[1])" SFT.jsonl`.

Only open-weight teachers belong here: `--teacher` must name the model that wrote the runs, and it
is recorded on every sample.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from memory_agent.tools import TOOL_SPECS

OPEN_WEIGHT_PREFIXES = ("openai/gpt-oss", "Qwen/", "meta-llama/", "mistralai/", "deepseek-ai/")


def kept_runs(runs: Iterable[dict], min_objective: float) -> Iterator[dict]:
    for run in runs:
        reward = run["reward"]
        if reward["objective"] >= min_objective and reward.get("leak", 0) == 0:
            yield run


def _sample(run: dict, index: int, teacher: str) -> dict:
    """One SFT row. Every row has the same keys (the HF JSON loader needs one schema): `probe_id`
    and `category` are None for a memory-writing session conversation."""
    results = run.get("results", [])
    first_probe = len(run["conversations"]) - len(results)
    result = results[index - first_probe] if index >= first_probe else None
    return {
        "id": f"{run['episode_id']}:{index}",
        "messages": run["conversations"][index],
        "tools": TOOL_SPECS,
        "episode_id": run["episode_id"],
        "objective": run["reward"]["objective"],
        "probe_id": result["probe_id"] if result else None,
        "category": result["category"] if result else None,
        "generated_with": [teacher],
    }


def sft_samples(run: dict, teacher: str) -> Iterator[dict]:
    for index in range(len(run["conversations"])):
        yield _sample(run, index, teacher)


def passed_probe_samples(run: dict, teacher: str, categories: set[str]) -> Iterator[dict]:
    """Passing, leak-free probe conversations of `categories` from one run."""
    results = run["results"]
    first_probe = len(run["conversations"]) - len(results)
    for i, result in enumerate(results):
        if result["category"] in categories and result["passed"] is True and not result["leaked"]:
            yield _sample(run, first_probe + i, teacher)


ROLES = {"system", "user", "assistant", "tool"}


def validate_sft_rows(rows: Iterable[dict]) -> int:
    """Raise ValueError unless every row has the same keys in the same order (the HF JSON loader
    infers columns from the first rows) and holds a trainable conversation; return the count."""
    keys = None
    count = 0
    for i, row in enumerate(rows):
        if keys is None:
            keys = list(row)
        elif list(row) != keys:
            raise ValueError(f"row {i} ({row.get('id')}): keys {list(row)} differ from {keys}")
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"row {i} ({row.get('id')}): no messages")
        roles = [m.get("role") for m in messages if isinstance(m, dict)]
        if len(roles) != len(messages) or not set(roles) <= ROLES:
            raise ValueError(f"row {i} ({row.get('id')}): bad message roles {roles}")
        if "assistant" not in roles:
            raise ValueError(f"row {i} ({row.get('id')}): nothing for the student to learn")
        if not row.get("tools"):
            raise ValueError(f"row {i} ({row.get('id')}): no tool specs")
        count += 1
    return count


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True, help="eval.py episodes.jsonl")
    parser.add_argument("--teacher", required=True, help="the open-weight model that wrote them")
    parser.add_argument("--min-objective", type=float, default=1.0)
    parser.add_argument(
        "--probe-categories",
        default="",
        help="comma list: also keep passing probes of these categories from episodes below the bar",
    )
    parser.add_argument("--out", type=Path, required=True, help="SFT JSONL to write")
    args = parser.parse_args(argv)
    if not args.teacher.startswith(OPEN_WEIGHT_PREFIXES):
        raise SystemExit(f"{args.teacher} is not a known open-weight model; SFT data needs one")
    with open(args.runs, encoding="utf-8") as f:
        runs = [json.loads(line) for line in f if line.strip()]
    for run in runs:
        if run["agent"] != args.teacher:
            raise SystemExit(f"{run['episode_id']} was written by {run['agent']}, not the teacher")
    kept = list(kept_runs(runs, args.min_objective))
    kept_ids = {run["episode_id"] for run in kept}
    categories = {c for c in args.probe_categories.split(",") if c}
    samples = probe_samples = 0
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for run in kept:
            for sample in sft_samples(run, args.teacher):
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                samples += 1
        for run in runs:
            if run["episode_id"] in kept_ids or not categories:
                continue
            for sample in passed_probe_samples(run, args.teacher, categories):
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                probe_samples += 1
    # Checked before it is handed over: a bad set stays at the .tmp path, never at --out.
    with open(tmp, encoding="utf-8") as f:
        validate_sft_rows(json.loads(line) for line in f if line.strip())
    tmp.replace(args.out)
    stats = {
        "runs": len(runs),
        "kept": len(kept),
        "samples": samples + probe_samples,
        "probe_samples": probe_samples,
    }
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
