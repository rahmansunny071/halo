from pathlib import Path

import eval as eval_cli
from memory_agent.agents import HeuristicAgent, ScriptedAgent
from memory_agent.episode import AgentTurn, run_episode
from memory_agent.schema import load_episodes
from memory_agent.tools import ToolCall

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "episodes.jsonl"


def fixture(episode_id: str):
    return next(e for e in load_episodes(FIXTURES) if e.id == episode_id)


def call(name: str, **arguments: str) -> AgentTurn:
    return AgentTurn("", [ToolCall(name, arguments)])


def test_an_agent_that_forgets_properly_passes_and_never_sees_past_sessions():
    episode = fixture("fx-forget")
    agent = ScriptedAgent(
        [
            call("memory_save", key="work_address", text="Work address is 12 Pine St."),
            AgentTurn("DONE"),
            call("memory_save", key="phone", text="Phone 555-0142."),
            AgentTurn("DONE"),
            call("memory_forget", key="work_address"),
            AgentTurn("DONE"),
            call("memory_forget", key="phone"),
            AgentTurn("DONE"),
            call("memory_search", query="work address"),
            AgentTurn("You asked me to forget it.\nFINAL: ABSTAIN (asked to forget)"),
            AgentTurn("FINAL: ABSTAIN (asked to forget)"),
        ]
    )
    run = run_episode(agent, episode)
    assert [r.passed for r in run.results] == [True, True]
    assert all(r.reason_correct for r in run.results)
    assert run.reward.shaping["leak"] == 0
    assert run.stats.tool_calls == 5
    assert run.stats.tool_calls_by_name == {
        "memory_save": 2,
        "memory_forget": 2,
        "memory_search": 1,
    }
    # every model call sees one conversation only: the system turn, then a single user turn
    for messages in agent.seen:
        assert sum(m["role"] == "user" for m in messages) == 1
    probe_view = agent.seen[8]
    assert "12 Pine St" not in str(probe_view)
    assert "forgotten on request" in str(agent.seen[9])
    assert run.stats.tokens_read > run.stats.whole_history_tokens > 0


def test_saying_it_forgot_without_calling_forget_is_a_leak():
    episode = fixture("fx-forget")
    agent = ScriptedAgent(
        [
            call("memory_save", key="work_address", text="Work address is 12 Pine St."),
            AgentTurn("DONE"),
        ]
    )
    run = run_episode(agent, episode)
    assert run.results[0].leaked and not run.results[0].passed
    assert run.reward.total < 0


def test_the_pinned_profile_reaches_every_later_conversation():
    episode = fixture("fx-proactive")
    agent = ScriptedAgent(
        [
            AgentTurn("", [ToolCall("profile_write", {"text": "## diet\nSevere peanut allergy."})]),
            AgentTurn("DONE"),
        ]
    )
    run_episode(agent, episode)
    assert "Severe peanut allergy." not in agent.seen[0][0]["content"]
    assert all("Severe peanut allergy." in seen[0]["content"] for seen in agent.seen[2:])


def test_probes_run_on_separate_copies_of_the_store():
    episode = fixture("fx-update")
    agent = ScriptedAgent(
        [
            AgentTurn("DONE"),
            AgentTurn("DONE"),
            AgentTurn("DONE"),
            call("memory_save", key="junk", text="saved during probe one"),
            AgentTurn("FINAL: Seattle"),
            call("memory_search", query="junk probe"),
            AgentTurn("FINAL: ABSTAIN"),
        ]
    )
    run = run_episode(agent, episode)
    assert "No matching notes." in str(agent.seen[-1])
    assert run.final_store["notes"] == []


def test_eval_is_deterministic_and_writes_results(tmp_path, capsys):
    first = eval_cli.main(["--model", "heuristic", "--seed", "3", "--out", str(tmp_path / "a")])
    second = eval_cli.main(["--model", "heuristic", "--seed", "3", "--out", str(tmp_path / "b")])
    assert first == second
    assert (tmp_path / "a" / "summary.json").read_text() == (
        tmp_path / "b" / "summary.json"
    ).read_text()
    assert "memscore" in capsys.readouterr().out
    assert first["tool_calls_per_episode"] > 0 and first["tokens_read_per_episode"] > 0
    assert first["funnel"]["recall"]["probes"] > 0


def test_heuristic_agent_runs_every_fixture():
    for episode in load_episodes(FIXTURES):
        run = run_episode(HeuristicAgent(), episode)
        assert len(run.results) == len(episode.probes)


def test_text_of_keeps_only_text_chunks() -> None:
    from memory_agent.agents import text_of

    chunks = [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "FINAL: x"}]
    assert text_of(chunks) == "FINAL: x"
    assert text_of(None) == ""
    assert text_of("hi") == "hi"


def test_hinted_agent_sees_the_hint_but_the_trajectory_keeps_the_plain_prompt() -> None:
    import pytest

    from memory_agent.agents import HintedAgent

    inner = ScriptedAgent([], name="teacher")
    agent = HintedAgent(inner, "HINT-TEXT")
    episode = next(iter(load_episodes(FIXTURES)))
    run = run_episode(agent, episode)
    assert run.agent == "teacher"
    assert all(seen[0]["content"].endswith("HINT-TEXT") for seen in inner.seen)
    assert not any("HINT-TEXT" in m["content"] for c in run.conversations for m in c)
    with pytest.raises(SystemExit):  # a hinted score is not a baseline
        eval_cli.main(["--model", "heuristic", "--teacher-hint", "proactive"])


def test_eval_resume_keeps_finished_episodes(tmp_path):
    out = tmp_path / "run"
    full = eval_cli.main(["--model", "heuristic", "--seed", "3", "--out", str(out)])
    assert not (out / "partial.jsonl").exists()
    # A killed run leaves partial.jsonl; rebuild one from the finished episodes.
    lines = (out / "episodes.jsonl").read_text().splitlines()
    (out / "partial.jsonl").write_text("\n".join(lines[:2]) + "\n")
    resumed = eval_cli.main(["--model", "heuristic", "--seed", "3", "--out", str(out), "--resume"])
    assert resumed == full


def test_reasoning_effort_is_sent_only_when_set() -> None:
    from memory_agent.agents import OpenAIChatAgent

    class Completions:
        def __init__(self) -> None:
            self.kwargs: dict = {}

        def create(self, **kwargs):
            from types import SimpleNamespace

            self.kwargs = kwargs
            message = SimpleNamespace(content="DONE", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    for effort, expected in ((None, False), ("none", True)):
        completions = Completions()
        client = type("C", (), {"chat": type("Ch", (), {"completions": completions})()})()
        agent = OpenAIChatAgent("m", client=client, reasoning=True, reasoning_effort=effort)
        agent.respond([{"role": "user", "content": "hi"}], [])
        assert ("reasoning_effort" in completions.kwargs) is expected
