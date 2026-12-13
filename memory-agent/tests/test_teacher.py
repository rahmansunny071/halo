import json
from pathlib import Path

import pytest

import teacher


def _run(episode_id: str, objective: float, leak: float = 0.0, agent: str = "openai/gpt-oss-120b"):
    return {
        "episode_id": episode_id,
        "agent": agent,
        "reward": {"objective": objective, "leak": leak},
        "conversations": [
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "DONE"}],
            [{"role": "user", "content": "q"}, {"role": "assistant", "content": "FINAL: a"}],
        ],
        "results": [
            {"probe_id": "p1", "category": "proactive", "passed": True, "leaked": False},
        ],
    }


def test_keeps_only_clean_runs_over_the_bar(tmp_path: Path) -> None:
    runs = tmp_path / "episodes.jsonl"
    rows = [_run("a", 1.0), _run("b", 0.8), _run("c", 1.0, leak=-1.0)]
    runs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "sft.jsonl"
    stats = teacher.main(
        ["--runs", str(runs), "--teacher", "openai/gpt-oss-120b", "--out", str(out)]
    )
    assert stats == {"runs": 3, "kept": 1, "samples": 2, "probe_samples": 0}
    sample = json.loads(out.read_text().splitlines()[0])
    assert sample["generated_with"] == ["openai/gpt-oss-120b"] and sample["tools"]


def test_refuses_closed_or_mismatched_teacher(tmp_path: Path) -> None:
    runs = tmp_path / "episodes.jsonl"
    runs.write_text(json.dumps(_run("a", 1.0, agent="gpt-5")) + "\n")
    out = str(tmp_path / "sft.jsonl")
    with pytest.raises(SystemExit):
        teacher.main(["--runs", str(runs), "--teacher", "gpt-5", "--out", out])
    with pytest.raises(SystemExit):
        teacher.main(["--runs", str(runs), "--teacher", "openai/gpt-oss-120b", "--out", out])


def test_keeps_passing_probes_from_runs_below_the_bar(tmp_path: Path) -> None:
    below = _run("b", 0.5)
    failed = _run("c", 0.5)
    failed["results"][0]["passed"] = False
    other = _run("d", 0.5)
    other["results"][0]["category"] = "recall"
    runs = tmp_path / "episodes.jsonl"
    rows = [_run("a", 1.0), below, failed, other]
    runs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "sft.jsonl"
    args = ["--runs", str(runs), "--teacher", "openai/gpt-oss-120b", "--out", str(out)]
    stats = teacher.main([*args, "--probe-categories", "proactive"])
    assert stats == {"runs": 4, "kept": 1, "samples": 3, "probe_samples": 1}
    probe = json.loads(out.read_text().splitlines()[-1])
    assert probe["id"] == "b:1" and probe["messages"][0] == {"role": "user", "content": "q"}
    assert probe["category"] == "proactive" and probe["probe_id"] == "p1"


def test_every_row_has_the_same_keys(tmp_path: Path) -> None:
    runs = tmp_path / "episodes.jsonl"
    rows = [_run("a", 1.0), _run("b", 0.5)]
    runs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "sft.jsonl"
    args = ["--runs", str(runs), "--teacher", "openai/gpt-oss-120b", "--out", str(out)]
    teacher.main([*args, "--probe-categories", "proactive"])
    samples = [json.loads(line) for line in out.read_text().splitlines()]
    assert len({tuple(s) for s in samples}) == 1  # one schema, in one key order
    assert samples[0]["category"] is None and samples[1]["category"] == "proactive"


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        ({"probe_id": "p1"}, "keys"),  # the Dec 5 two-shape file
        ({"messages": []}, "no messages"),
        ({"messages": [{"role": "user", "content": "hi"}]}, "nothing for the student"),
        ({"messages": [{"role": "narrator", "content": "x"}]}, "bad message roles"),
        ({"tools": []}, "no tool specs"),
    ],
)
def test_a_bad_row_is_caught_before_handoff(bad: dict, why: str) -> None:
    from teacher import validate_sft_rows

    good = {
        "id": "e:0",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
        "tools": [{"type": "function"}],
    }
    assert validate_sft_rows([good, good]) == 2
    row = {**good, **bad}
    with pytest.raises(ValueError, match=why):
        validate_sft_rows([good, row])
