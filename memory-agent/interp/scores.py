"""Per-checkpoint test scores read from the saved eval folders (no new evals are run)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from interp.checkpoints import CHECKPOINTS, Checkpoint

CATEGORIES = ("recall", "update", "forget", "proactive", "abstain")


@dataclass(frozen=True)
class CheckpointScores:
    checkpoint: str
    step: int
    branch: str
    seeds: int
    judged_memscore: float | None  # 0-100, mean over seeds with a judged summary
    code: dict[str, float]  # code-scored category rates, 0-100, mean over seeds
    leaks: float  # leaked forget probes per 300-episode run, mean over seeds


def read_scores(evals_root: Path, ckpt: Checkpoint) -> CheckpointScores | None:
    """Mean over `seed*/` folders; None when the checkpoint has no eval folder."""
    seeds = sorted((evals_root / ckpt.eval_dir).glob("seed*/summary.json")) if ckpt.eval_dir else []
    if not seeds:
        return None
    code = [json.loads(p.read_text()) for p in seeds]
    judged = [
        json.loads(p.read_text())["memscore"] * 100
        for p in (s.with_name("summary_judged.json") for s in seeds)
        if p.exists()
    ]
    return CheckpointScores(
        checkpoint=ckpt.name,
        step=ckpt.step,
        branch=ckpt.branch,
        seeds=len(code),
        judged_memscore=mean(judged) if judged else None,
        code={c: mean(s[c] for s in code) * 100 for c in (*CATEGORIES, "memscore")},
        leaks=mean(s["leaks"] for s in code),
    )


def read_all_scores(evals_root: Path) -> list[CheckpointScores]:
    return [s for c in CHECKPOINTS if (s := read_scores(evals_root, c)) is not None]
