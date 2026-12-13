"""Issue #75: abstaining when a memory_search result held the answer (memory_agent.overabstain)."""

import json
from pathlib import Path

import pytest

import eval as eval_mod
from memory_agent import overabstain
from memory_agent.schema import Check
from memory_agent.scoring import ProbeResult, RewardWeights, episode_reward
from memory_agent.store import MemoryStore

DATA = Path(__file__).resolve().parents[1] / "fixtures" / "episodes.jsonl"
CHECK = Check(must_include=[["Seattle"]], must_exclude=["Austin"])


def _convo(result: str, final: str, tool: str = "memory_search") -> list[dict]:
    call = {"id": "c1", "type": "function", "function": {"name": tool, "arguments": "{}"}}
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Where do I live now?"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": result},
        {"role": "assistant", "content": f"FINAL: {final}"},
    ]


@pytest.mark.parametrize(
    ("result", "final", "tool", "expected"),
    [
        ("home_city - now: Seattle; before: Austin", "ABSTAIN (never told)", "memory_search",
         (True, True)),
        ("home_city - now: Seattle; before: Austin", "Seattle", "memory_search", (True, False)),
        ("No matching notes.", "ABSTAIN (never told)", "memory_search", (False, False)),
        ("Saved 'home_city'. Seattle", "ABSTAIN (never told)", "memory_save", (False, False)),
    ],
)  # fmt: skip
def test_found_and_abstained(result: str, final: str, tool: str, expected: tuple) -> None:
    assert overabstain.found_and_abstained(CHECK, _convo(result, final, tool)) == expected


def test_only_answerable_code_probes_count() -> None:
    assert overabstain.answerable(CHECK)
    assert not overabstain.answerable(Check(abstain="never_said"))
    assert not overabstain.answerable(Check(judge_only=True, reference_answer="x"))


def test_rate_is_abstained_over_found() -> None:
    cases = [
        {"category": "update", "found": True, "abstained": True},
        {"category": "update", "found": True, "abstained": False},
        {"category": "update", "found": False, "abstained": False},
        {"category": "recall", "found": True, "abstained": False},
    ]
    s = overabstain.summarize(cases)
    assert s["found_update_abstain_rate"] == 0.5
    assert s["update+recall"] == {"found": 3, "abstained": 1, "rate": 0.3333}
    assert overabstain.summarize([])["found_update_abstain_rate"] is None


def test_reward_term_is_off_by_default_and_penalizes_when_set() -> None:
    results = [ProbeResult("p", "update", "U1", passed=False, found_abstain=True)]
    off = episode_reward(results, MemoryStore())
    assert "found_abstain" not in off.shaping  # every reward so far is unchanged
    on = episode_reward(results, MemoryStore(), RewardWeights(found_abstain_penalty=0.3))
    assert on.shaping["found_abstain"] == pytest.approx(-0.3)


def test_eval_summary_reports_the_rate(tmp_path: Path) -> None:
    summary = eval_mod.main(["--model", "heuristic", "--data", str(DATA), "--out", str(tmp_path)])
    block = summary["found_abstain"]
    assert set(block) == {"found_update_abstain_rate", "update", "recall", "update+recall"}
    assert json.loads((tmp_path / "summary.json").read_text())["found_abstain"] == block
    assert summary["lookup"] == "original" and summary["prompt"] == "v1"
