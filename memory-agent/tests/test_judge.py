from pathlib import Path

import pytest

import budget
import eval as eval_cli
from memory_agent.agents import HeuristicAgent
from memory_agent.episode import run_episode
from memory_agent.judge import DecisionJudge
from memory_agent.schema import load_episodes
from memory_agent.scoring import ProbeResult

RESULT = ProbeResult("p1", "recall", "CM-user_facts", passed=None, detail="judge only")


class FakePost:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, path: str, body: dict) -> dict:
        self.calls.append((path, body))
        return self.response


def test_openai_decisions_predicate() -> None:
    post = FakePost(
        {"answers": [{"type": "predicate", "name": "match", "probability": 0.9}], "usage": {}}
    )
    judged = DecisionJudge("openai", post).judge(RESULT, "Q?", "74,530 miles", "FINAL: 74,530")
    path, body = post.calls[0]
    assert path == "/decisions" and body["model"] == "gpt-6-luna"
    assert body["questions"][0]["type"] == "predicate" and "74,530 miles" in body["input"]
    assert judged.passed is True and judged.detail == "judge p=0.90"


def test_openrouter_decisions_noul_and_refusal() -> None:
    post = FakePost({"answers": {"match": {"type": "noul", "noul": 0.2}}, "usage": {}})
    judge = DecisionJudge("openrouter", post)
    assert judge.judge(RESULT, "Q?", "ref", "ans").passed is False
    assert post.calls[0][0] == "/alpha/decisions"
    assert post.calls[0][1]["questions"]["match"]["type"] == "noul"
    post.response = {"answers": {"match": {"type": "refusal"}}}
    assert judge.judge(RESULT, "Q?", "ref", "ans").passed is None


def test_reported_cost_goes_to_the_judge_earmark(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(budget, "LEDGER", tmp_path / "ledger.jsonl")
    meter = budget.SpendMeter("openrouter", 0, 0, env={}, purpose="judge")
    post = FakePost({"answers": {"match": {"type": "noul", "noul": 0.7}}, "usage": {"cost": 0.002}})
    DecisionJudge("openrouter", post, meter=meter).judge(RESULT, "Q?", "ref", "ans")
    assert budget.ledger_spend("openrouter", "judge") == pytest.approx(0.002)


def test_judge_runs_fills_only_judge_only_probes() -> None:
    episodes = load_episodes(eval_cli.DEFAULT_DATA)
    episode = episodes[0]
    first = episode.probes[0]
    check = first.check.model_copy(update={"judge_only": True, "reference_answer": "ref"})
    episode = episode.model_copy(
        update={"probes": [first.model_copy(update={"check": check}), *episode.probes[1:]]}
    )
    run = run_episode(HeuristicAgent(), episode)
    first_reply = run.conversations[len(run.conversations) - len(run.results)]
    first_reply.append({"role": "assistant", "content": "It was Austin.\nFINAL: Austin"})
    post = FakePost({"answers": [{"type": "predicate", "probability": 0.8}], "usage": {}})
    judged = eval_cli.judge_runs(DecisionJudge("openai", post), [run], {episode.id: episode})
    assert len(post.calls) == 1
    assert (
        "FINAL" not in post.calls[0][1]["input"].split("Assistant's answer:")[1]
    )  # FINAL text only
    assert judged[episode.id][0].passed is True
    assert [r.passed for r in judged[episode.id][1:]] == [r.passed for r in run.results[1:]]
    summary = eval_cli.judge_summary([run], judged, "openai")
    assert summary["judged_probes"] == 1 and summary["judged_pass_rate"] == 1.0


def test_judge_runs_fails_an_abstention_without_a_call() -> None:
    episodes = load_episodes(eval_cli.DEFAULT_DATA)
    episode = episodes[0]
    first = episode.probes[0]
    check = first.check.model_copy(update={"judge_only": True, "reference_answer": "ref"})
    episode = episode.model_copy(
        update={"probes": [first.model_copy(update={"check": check}), *episode.probes[1:]]}
    )
    run = run_episode(HeuristicAgent(), episode)
    first_reply = run.conversations[len(run.conversations) - len(run.results)]
    first_reply.append({"role": "assistant", "content": "FINAL: ABSTAIN (never told)"})
    post = FakePost({"answers": [{"type": "predicate", "probability": 0.9}], "usage": {}})
    judged = eval_cli.judge_runs(DecisionJudge("openai", post), [run], {episode.id: episode})
    assert not post.calls
    assert judged[episode.id][0].passed is False


def test_rejudge_uses_saved_replies(tmp_path: Path) -> None:
    import json
    from dataclasses import asdict

    import rejudge

    episodes = load_episodes(eval_cli.DEFAULT_DATA)
    episode = episodes[0]
    first = episode.probes[0]
    check = first.check.model_copy(update={"judge_only": True, "reference_answer": "ref"})
    episode = episode.model_copy(
        update={"probes": [first.model_copy(update={"check": check}), *episode.probes[1:]]}
    )
    run = run_episode(HeuristicAgent(), episode)
    run.conversations[len(run.conversations) - len(run.results)].append(
        {"role": "assistant", "content": "FINAL: Austin"}
    )
    row = {
        "episode_id": run.episode_id,
        "results": [asdict(r) for r in run.results],
        "conversations": run.conversations,
    }
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    runs = rejudge.load_runs(tmp_path / "episodes.jsonl")
    post = FakePost({"answers": [{"type": "predicate", "probability": 0.7}], "usage": {}})
    summary = rejudge.rejudge(runs, {episode.id: episode}, DecisionJudge("openai", post))
    assert len(post.calls) == 1 and summary["judge"]["judged_probes"] == 1
    assert summary["memscore_code"] == rejudge.memscore(run.results)["memscore"]


def test_rejudge_saves_judgments_and_never_judges_an_episode_twice(tmp_path: Path) -> None:
    import json
    from dataclasses import asdict

    import rejudge

    episode = load_episodes(eval_cli.DEFAULT_DATA)[0]
    first = episode.probes[0]
    check = first.check.model_copy(update={"judge_only": True, "reference_answer": "ref"})
    episode = episode.model_copy(
        update={"probes": [first.model_copy(update={"check": check}), *episode.probes[1:]]}
    )
    run = run_episode(HeuristicAgent(), episode)
    run.conversations[len(run.conversations) - len(run.results)].append(
        {"role": "assistant", "content": "FINAL: Austin"}
    )
    row = {
        "episode_id": run.episode_id,
        "results": [asdict(r) for r in run.results],
        "conversations": run.conversations,
    }
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    runs = rejudge.load_runs(tmp_path / "episodes.jsonl")
    saved = tmp_path / "judged.jsonl"
    post = FakePost({"answers": [{"type": "predicate", "probability": 0.7}], "usage": {}})
    first_pass = rejudge.rejudge(
        runs, {episode.id: episode}, DecisionJudge("openai", post), saved=saved
    )
    assert len(post.calls) == 1 and saved.exists()
    again = rejudge.rejudge(runs, {episode.id: episode}, DecisionJudge("openai", post), saved=saved)
    assert len(post.calls) == 1  # read back, not judged again
    assert again["memscore"] == first_pass["memscore"]
