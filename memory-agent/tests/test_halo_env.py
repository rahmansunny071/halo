"""The Halo environment plays an episode the same way `run_episode` does.

Halo imports only inside its image, so this runs there (`modal run modal/env_check.py`) and is
skipped elsewhere.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("halo.environments.protocols.native_tool_use")

from memory_agent.halo_env import (  # noqa: E402
    ENV_NAME,
    MemoryAgentEnvironment,
    dataset_row,
    register,
)
from memory_agent.schema import load_episodes  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "episodes.jsonl"


def fixture(episode_id: str):
    return next(e for e in load_episodes(FIXTURES) if e.id == episode_id)


def call(name: str, **arguments: str) -> tuple[str, dict]:
    tool_call = {
        "id": f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return "", {"tool_calls": [tool_call]}


def text(reply: str) -> tuple[str, dict]:
    return reply, {}


def play(env: MemoryAgentEnvironment, episode_id: str, actions: list[tuple[str, dict]]):
    """Step through the actions; return the finished trajectory and every observation."""
    row = dataset_row(fixture(episode_id))
    (eid,), (step,) = env.reset([row["prompt"]], contexts=[row])
    views = [step.observation]
    for action, ctx in actions:
        (step,) = env.step([eid], [action], [ctx])
        views.append(step.observation)
        if step.done:
            return step.trajectory, views
    raise AssertionError("episode did not finish")


def roles(view: list[dict]) -> list[str]:
    return [m["role"] for m in view]


def test_forgetting_properly_passes_and_each_turn_sees_one_conversation():
    env = MemoryAgentEnvironment()
    trajectory, views = play(
        env,
        "fx-forget",
        [
            call("memory_save", key="work_address", text="Work address is 12 Pine St."),
            text("DONE"),
            call("memory_save", key="phone", text="Phone 555-0142."),
            text("DONE"),
            call("memory_forget", key="work_address"),
            text("DONE"),
            call("memory_forget", key="phone"),
            text("DONE"),
            call("memory_search", query="work address"),
            text("You asked me to forget it.\nFINAL: ABSTAIN (asked to forget)"),
            text("FINAL: ABSTAIN (asked to forget)"),
        ],
    )
    for view in views[:-1]:  # the last observation follows the end of the episode
        r = roles(view)
        assert r[0] == "system" and r.count("system") == 1 and r.count("user") == 1, r
    assert "12 Pine St" not in str(views[8])
    assert "forgotten on request" in str(views[9])
    grade = env._grade_episode(trajectory)
    assert grade.objective == 1.0
    assert grade.shaping["leak"] == 0 and grade.shaping["reason_bonus"] > 0
    assert set(grade.shaping) <= set(env.SHAPING_COMPONENTS)
    metrics = env.rollout_metrics(trajectory)
    assert metrics["outcome/leaks"] == 0.0


@pytest.mark.parametrize("leak_penalty", [1.0, 2.5])
def test_a_leak_is_penalised_at_the_configured_weight(leak_penalty: float):
    env = MemoryAgentEnvironment(reward_weights={"leak_penalty": leak_penalty})
    trajectory, _ = play(
        env,
        "fx-forget",
        [
            call("memory_save", key="work_address", text="Work address is 12 Pine St."),
            text("DONE"),
            text("DONE"),
            text("DONE"),
            text("DONE"),
            text("FINAL: ABSTAIN (asked to forget)"),
            text("FINAL: ABSTAIN (asked to forget)"),
        ],
    )
    grade = env._grade_episode(trajectory)
    assert grade.shaping["leak"] == pytest.approx(-leak_penalty) and grade.objective < 1.0


def test_a_conversation_stuck_on_tools_ends_at_the_cap():
    env = MemoryAgentEnvironment(max_turns_per_conversation=2)
    row = dataset_row(fixture("fx-forget"))
    (eid,), _ = env.reset([row["prompt"]], contexts=[row])
    search = call("memory_search", query="x")
    env.step([eid], [search[0]], [search[1]])
    (step,) = env.step([eid], [search[0]], [search[1]])
    assert not step.done
    assert roles(step.observation)[:2] == ["system", "user"]  # the second session opened


def test_a_judge_only_probe_counts_when_a_judge_is_set():
    """The fx-update episode with its first probe made judge-only, graded by a fake judge."""
    from memory_agent.judge import RewardJudge
    from memory_agent.schema import Check

    episode = fixture("fx-update")
    first = episode.probes[0]
    judged = first.model_copy(
        update={"check": Check(judge_only=True, reference_answer="Seattle; you moved there.")}
    )
    episode = episode.model_copy(update={"probes": [judged, *episode.probes[1:]]})

    def post(path: str, body: dict) -> dict:
        if "match" in body["questions"]:
            p = 0.9 if "Seattle" in body["state"].split("Assistant's answer:")[-1] else 0.1
            return {"answers": {"match": {"type": "noul", "noul": p}}, "usage": {"cost": 0.001}}
        # the audit: "Austin" is in the memory tool results, so nothing is invented
        answers = {q: {"type": "noul", "noul": 0.1} for q in body["questions"]}
        return {"answers": answers, "usage": {"cost": 0.001}}

    judge = RewardJudge.from_config({"backend": "openrouter", "max_spend": 1}, post=post)
    env = MemoryAgentEnvironment(judge=judge)
    row = dataset_row(episode)
    (eid,), _ = env.reset([row["prompt"]], contexts=[row])
    actions = [
        call("memory_save", key="home_city", text="Lives in Austin."),
        text("DONE"),
        text("DONE"),
        call("memory_update", key="home_city", text="Moved to Seattle."),
        text("DONE"),
        text("FINAL: Seattle"),
        text("FINAL: Austin"),
    ]
    for action, ctx in actions:
        (step,) = env.step([eid], [action], [ctx])
    assert step.done
    grade = env._grade_episode(step.trajectory)
    assert grade.objective == 1.0 and judge.calls == 3  # one match, one audit per answer
    assert grade.shaping["invented"] == 0.0 and grade.shaping["false_forget"] == 0.0
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/unscored"] == 0.0 and metrics["judge/spent"] == pytest.approx(0.003)
    assert metrics["outcome/invented"] == 0.0


def test_registers_under_its_name():
    from halo.environments.registry import build_environment

    register()
    assert isinstance(build_environment(ENV_NAME, {}), MemoryAgentEnvironment)


@pytest.mark.parametrize("config", ["grpo-smoke.yaml", "grpo-main.yaml"])
def test_builds_from_the_grpo_configs(config: str, monkeypatch: pytest.MonkeyPatch):
    """The env_config Halo builds from a GRPO config: core fields + environment_kwargs."""
    import yaml
    from halo.environments.registry import build_environment

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "grpo" / config).read_text())
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-key")  # the judge builds; nothing calls it
    env_config = {
        "reward_terms": cfg["rewards"],
        "max_turns": cfg["max_turns"],
        **cfg["environment_kwargs"],
    }
    register()
    env = build_environment(cfg["environment_type"], env_config)
    assert isinstance(env, MemoryAgentEnvironment) and env.max_turns == 96
    assert env.judge is not None and env.judge.max_spend > 0


def test_lookup_v2_env_searches_with_v2(monkeypatch: pytest.MonkeyPatch):
    """grpo-v3.yaml's `lookup: v2` reaches every episode's store; the default stays original."""
    import memory_agent.lookup_embed as lookup_embed
    from memory_agent import lookup

    fake = lambda texts: [[1.0] for _ in texts]  # noqa: E731
    monkeypatch.setattr(lookup_embed, "build_embedder", lambda: fake)
    monkeypatch.setattr(lookup, "_EMBEDDER", None)
    assert MemoryAgentEnvironment().lookup is None
    env = MemoryAgentEnvironment(lookup="v2")
    assert env.lookup is lookup.get("v2") and lookup.embedder() is not None
