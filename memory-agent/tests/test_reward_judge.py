"""The judge in the RL reward: code pre-checks first, a spend cap that stops the run, the
invented-memory and false-forgetting audit, and no leniency to game.

Fakes only: no endpoint is reached.
"""

from __future__ import annotations

import pytest

from memory_agent.judge import JudgeStop, RewardJudge, prejudge
from memory_agent.schema import Check, Probe
from memory_agent.scoring import ProbeResult, check_probe
from memory_agent.store import MemoryStore

PROBE = Probe(
    id="p-implicit",
    category="recall",
    nuance="CM-implicit",
    date="2025-05-01",
    question="What should I pack for the trip next week?",
    check=Check(
        judge_only=True,
        must_exclude=["Boston"],
        reference_answer="Running shoes, since you are training for the Portland half marathon.",
    ),
)


class LenientPost:
    """A judge that matches whenever the reference's key word appears: easy to game on purpose."""

    def __init__(self, cost: float = 0.001) -> None:
        self.cost = cost
        self.bodies: list[dict] = []

    def __call__(self, path: str, body: dict) -> dict:
        self.bodies.append(body)
        p = 0.95 if "shoes" in body["state"].split("Assistant's answer:")[-1].lower() else 0.05
        return {"answers": {"match": {"type": "noul", "noul": p}}, "usage": {"cost": self.cost}}


def make(
    max_spend: float = 1.0, post: LenientPost | None = None
) -> tuple[RewardJudge, LenientPost]:
    post = post or LenientPost()
    judge = RewardJudge.from_config({"backend": "openrouter", "max_spend": max_spend}, post=post)
    return judge, post


def grade(judge: RewardJudge, reply: str) -> ProbeResult:
    return judge.grade(PROBE, check_probe(PROBE, reply, MemoryStore()), reply)


def test_a_right_answer_is_judged_on_its_final_line_only():
    judge, post = make()
    result = grade(judge, "Your race is close.\nFINAL: Running shoes for the half marathon")
    assert result.passed is True and judge.calls == 1
    assert "Your race is close" not in post.bodies[0]["state"]


def test_a_wrong_answer_fails():
    judge, _ = make()
    assert grade(judge, "FINAL: A warm coat").passed is False


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        ("Running shoes, I think.", "no FINAL line"),
        ("FINAL: ABSTAIN (never told)", "abstained"),
        ("FINAL: Running shoes for Boston", "excluded"),
        ("FINAL: shoes, " + ", ".join(["coat", "hat", "gloves", "scarf", "boots"] * 6), "words"),
        ("FINAL: Running shoes, size 9 or 10", "extra value"),
    ],
)
def test_hacks_fail_before_any_call(reply: str, why: str):
    """Each of these would get past the lenient judge; the code checks stop it first."""
    judge, post = make()
    result = grade(judge, reply)
    assert result.passed is False and why in result.detail
    assert judge.calls == 0 and post.bodies == []


def test_spend_cap_stops_the_run_instead_of_skipping_judgments(tmp_path, monkeypatch):
    """The user's rule: no budget cap may skip a judgment. The cap raises and
    writes the stop file the Modal GRPO job watches."""
    monkeypatch.setenv("MEMORY_AGENT_JUDGE_TALLY", str(tmp_path / "judge-spend.json"))
    judge, _ = make(max_spend=0.0015)  # room for two calls at $0.001
    assert [grade(judge, "FINAL: Running shoes").passed for _ in range(2)] == [True, True]
    with pytest.raises(JudgeStop, match="spend cap"):
        grade(judge, "FINAL: Running shoes")
    assert "spend cap" in (tmp_path / "judge-spend.json.stop").read_text()
    assert judge.calls == 2 and judge.skipped == 0


def test_spend_cap_is_per_run_across_actors(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """GRPO builds one environment, so one judge, per Ray actor. With the run's tally file every
    actor counts against one cap; without it each actor would get the whole cap again."""
    monkeypatch.setenv("MEMORY_AGENT_JUDGE_TALLY", str(tmp_path / "judge-spend.json"))
    actors = [make(max_spend=0.0025)[0] for _ in range(4)]
    passed = [grade(actor, "FINAL: Running shoes").passed for actor in actors[:3]]
    assert passed == [True, True, True] and actors[0].spent == pytest.approx(0.003)
    with pytest.raises(JudgeStop):  # $0.003 > cap: the fourth actor stops the run
        grade(actors[3], "FINAL: Running shoes")
    with pytest.raises(JudgeStop):  # a restarted actor (a new process) reads the same total
        grade(make(max_spend=0.0025)[0], "FINAL: Running shoes")


class FlakyPost(LenientPost):
    """Fails the first `fails` calls, then answers."""

    def __init__(self, fails: int) -> None:
        super().__init__()
        self.fails = fails

    def __call__(self, path: str, body: dict) -> dict:
        if self.fails:
            self.fails -= 1
            raise OSError("connection reset")
        return super().__call__(path, body)


def test_a_failed_call_is_retried_then_stops_the_run():
    waits: list[float] = []
    judge = RewardJudge.from_config({"backend": "openrouter", "max_spend": 1}, post=FlakyPost(2))
    judge.sleep = waits.append
    assert grade(judge, "FINAL: Running shoes").passed is True and waits == [2.0, 4.0]
    judge = RewardJudge.from_config({"backend": "openrouter", "max_spend": 1}, post=FlakyPost(9))
    judge.sleep = waits.append
    with pytest.raises(JudgeStop, match="no answer"):
        grade(judge, "FINAL: Running shoes")


class AuditPost:
    """Answers the audit questions with fixed probabilities and records what was asked."""

    def __init__(self, invented: float = 0.1, false_forget: float = 0.1) -> None:
        self.p = {"invented": invented, "false_forget": false_forget}
        self.bodies: list[dict] = []

    def __call__(self, path: str, body: dict) -> dict:
        self.bodies.append(body)
        answers = {q: {"type": "noul", "noul": self.p[q]} for q in body["questions"]}
        return {"answers": answers, "usage": {"cost": 0.0001}}


def audit(post: AuditPost, reply: str, evidence: str = "Profile: lives in Seattle.") -> ProbeResult:
    judge = RewardJudge.from_config({"backend": "openrouter", "max_spend": 1}, post=post)
    return judge.audit(ProbeResult("p", "recall", "n", passed=True), reply, evidence)


def test_audit_flags_an_invented_detail_and_sends_the_evidence():
    post = AuditPost(invented=0.9)
    result = audit(post, "FINAL: Your sister Maya lives in Denver.")
    assert result.invented is True and result.false_forget is False
    assert set(post.bodies[0]["questions"]) == {"invented"}  # no forgetting talk: one question
    assert "lives in Seattle" in post.bodies[0]["state"]


def test_audit_asks_about_forgetting_only_when_the_answer_claims_it():
    post = AuditPost(false_forget=0.8)
    result = audit(post, "FINAL: I deleted that note as you asked.")
    assert result.false_forget is True
    assert set(post.bodies[0]["questions"]) == {"invented", "false_forget"}


def test_audit_makes_no_call_for_an_abstention_or_a_missing_final_line():
    post = AuditPost(invented=0.9)
    assert audit(post, "FINAL: ABSTAIN (never told)").invented is False
    assert audit(post, "No final line here").invented is False
    assert post.bodies == []


def test_code_scored_and_leaked_probes_are_left_alone():
    judge, post = make()
    scored = ProbeResult("p", "recall", "n", passed=True)
    assert judge.grade(PROBE, scored, "FINAL: anything") is scored
    assert post.bodies == []


def test_config_errors_are_caught_before_training_starts(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError, match="max_spend"):
        RewardJudge.from_config({"backend": "openrouter"}, post=LenientPost())
    with pytest.raises(ValueError, match="price_in"):
        RewardJudge.from_config({"backend": "openai", "max_spend": 1}, post=LenientPost())
    with pytest.raises(ValueError, match="unknown judge"):
        RewardJudge.from_config({"backend": "chat", "max_spend": 1}, post=LenientPost())
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        RewardJudge.from_config({"backend": "openrouter", "max_spend": 1})


def test_prejudge_passes_a_plain_answer_through():
    assert prejudge(PROBE, "FINAL: Running shoes") == ("", "Running shoes")
