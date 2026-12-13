"""eval.py never loses or silently discards paid episodes: resume, overwrite and run identity.

The heuristic agent stands in for a model: nothing is called.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import eval as eval_mod

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "fixtures" / "episodes.jsonl"


def run(out: Path, *extra: str) -> dict:
    return eval_mod.main(["--model", "heuristic", "--data", str(DATA), "--out", str(out), *extra])


def test_a_rerun_without_resume_refuses_to_wipe_finished_episodes(tmp_path):
    run(tmp_path)
    with pytest.raises(SystemExit, match="--resume"):
        run(tmp_path)
    run(tmp_path, "--overwrite")  # an explicit choice


def test_resume_after_a_completed_run_reruns_nothing(tmp_path, monkeypatch):
    first = run(tmp_path)
    calls = []
    real = eval_mod.run_episode
    monkeypatch.setattr(eval_mod, "run_episode", lambda *a: calls.append(1) or real(*a))
    again = run(tmp_path, "--resume")
    assert calls == [] and again["memscore"] == first["memscore"]


def test_resume_survives_a_line_cut_off_by_a_kill(tmp_path):
    run(tmp_path)
    rows = (tmp_path / "episodes.jsonl").read_text().splitlines()
    (tmp_path / "episodes.jsonl").unlink()
    (tmp_path / "partial.jsonl").write_text("\n".join(rows[:-1]) + "\n" + rows[-1][:40])
    summary = run(tmp_path, "--resume")
    assert summary["episodes"] == len(rows)


def test_resume_refuses_a_different_run(tmp_path):
    run(tmp_path, "--seed", "0")
    with pytest.raises(SystemExit, match="different run"):
        run(tmp_path, "--seed", "1", "--resume")
    assert json.loads((tmp_path / "run.json").read_text())["seed"] == 0


def test_a_paid_endpoint_needs_somewhere_to_keep_episodes():
    with pytest.raises(SystemExit, match="--out"):
        eval_mod.main(["--model", "m", "--data", str(DATA), "--provider", "nebius", "--limit", "1"])
