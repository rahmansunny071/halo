"""The memory task as a Halo environment, for environmental GRPO (issue #6).

One Halo episode is one simulated user, the same `Episode` that `eval.py` runs: each past session
is shown after it ended so the model can update its memory, then each probe is a new conversation
answered from memory. It is the same flow as `episode.run_episode`, in a single trajectory:

- every conversation opens with its own system turn (that day's date and the pinned profile) and
  its user turn; `observation_view` shows the model only the current conversation, so it never
  sees a past session again (`rewrites_history_in_view`);
- a reply without tool calls ends the conversation: the next one is appended, or the episode ends
  after the last probe;
- probes run on a copy of the post-session store, as in `eval.py`, so they cannot affect each other;
- the grade is `scoring.episode_reward`: the objective is the probe pass rate, and its penalties
  and bonus (leaked forgotten values, memory over budget, an over-long profile, the right abstain
  reason) are Halo shaping terms;
- judge-only probes (about 16% of them) have no code check. With `environment_kwargs.judge` set
  (see `judge.RewardJudge.from_config`), a sponsor's decision-model endpoint grades them and they
  count in the objective; without it they stay unscored and the objective skips them.

Halo imports only inside its image. Register it in the training wrapper with `register()` and set
`environment_type: memory_agent`; the dataset row's `prompt` is the episode id and its `episode`
column (listed in `context_fields`) is the episode JSON.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, engine_view
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from memory_agent import lookup as lookup_mod
from memory_agent import overabstain
from memory_agent.episode import (
    MAX_MODEL_TURNS_PER_CONVERSATION,
    SESSION_PROMPT,
    SYSTEM_PROMPTS,
    render_probe,
    render_transcript,
    system_message,
)
from memory_agent.judge import RewardJudge
from memory_agent.schema import Episode
from memory_agent.scoring import RewardWeights, check_probe, episode_reward, parse_final
from memory_agent.store import MemoryStore
from memory_agent.tools import TOOL_SPECS, ToolCall, call_tool

ENV_NAME = "memory_agent"
EPISODE_FIELD = "episode"
STATE_KEY = "memory_agent"  # per-episode state on trajectory.info
SHAPING = ("leak", "reason_bonus", "memory_budget", "profile_budget", "invented", "false_forget")


def _parameters(spec: dict) -> list[ToolParameter]:
    params = spec["function"]["parameters"]
    required = set(params.get("required", []))
    return [
        ToolParameter(name=k, type=v["type"], description=v["description"], required=k in required)
        for k, v in params["properties"].items()
    ]


class MemoryAgentEnvironment(NativeToolUseEnvironment):
    """See the module docstring. Per-episode state lives on ``trajectory.info[STATE_KEY]``."""

    DEFAULT_MAX_TURNS = 96  # 4-8 sessions plus probes, a few turns each
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0  # the probes are the reward; no pay for calling tools
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    SHAPING_COMPONENTS = (*NativeToolUseEnvironment.SHAPING_COMPONENTS, *SHAPING)
    rewrites_history_in_view = True

    def __init__(
        self,
        max_turns_per_conversation: int = MAX_MODEL_TURNS_PER_CONVERSATION,
        reward_weights: dict[str, float] | None = None,
        judge: dict[str, Any] | RewardJudge | None = None,
        lookup: str = "original",
        prompt: str = "v1",
        **kwargs: Any,
    ) -> None:
        super().__init__(tool_registry=self._build_registry(), max_tool_calls_per_turn=5, **kwargs)
        self.max_turns_per_conversation = max_turns_per_conversation
        # `memory_search` internals (memory_agent.lookup); "original" is every number reported
        # before lookup v2. An embedding variant loads its embedder once, here.
        self.lookup = None if lookup == "original" else lookup_mod.get(lookup)
        if prompt not in SYSTEM_PROMPTS:
            raise ValueError(f"unknown prompt {prompt!r}; known: {', '.join(SYSTEM_PROMPTS)}")
        self.prompt = prompt  # system prompt version (episode.SYSTEM_PROMPTS)
        if self.lookup is not None and self.lookup.embed and lookup_mod.embedder() is None:
            from memory_agent.lookup_embed import build_embedder  # noqa: PLC0415 (optional extra)

            lookup_mod.set_embedder(build_embedder())
        self.weights = RewardWeights(**(reward_weights or {}))
        self.judge = RewardJudge.from_config(judge) if isinstance(judge, dict) else judge

    # --- tools -----------------------------------------------------------------------------------

    def _build_registry(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        for spec in TOOL_SPECS:
            name = spec["function"]["name"]
            registry.register(
                NativeTool(
                    name=name,
                    description=spec["function"]["description"],
                    parameters=_parameters(spec),
                    handler=self._handler(name),
                )
            )
        return registry

    def _handler(self, name: str):
        def run(**arguments: Any) -> str:
            trajectory = self.active_trajectory()
            if trajectory is None:
                raise RuntimeError("memory tools run only inside an episode")
            state = trajectory.info[STATE_KEY]
            # An `Error: ...` string is a legitimate negative answer, not a raised fault.
            return call_tool(state["store"], ToolCall(name, arguments), state["date"]).output

        run.__name__ = name
        return run

    # --- episode flow ----------------------------------------------------------------------------

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        raw = (context or {}).get(EPISODE_FIELD)
        if raw is None:
            raise ValueError(
                f"the dataset row has no '{EPISODE_FIELD}' column (add it to context_fields)"
            )
        episode = (
            Episode.model_validate_json(raw)
            if isinstance(raw, str)
            else Episode.model_validate(raw)
        )
        # No prompt messages: each conversation adds its own system and user turns below.
        trajectory = self._init_trajectory(
            [], context, extra_info=initial_tool_counters(self.tool_budgets)
        )
        trajectory.info[STATE_KEY] = {
            "episode": episode,
            "store": MemoryStore(self.lookup),
            "post_sessions": None,  # the store after the sessions; each probe gets a copy
            "conversation": -1,
            "turns_in_conversation": 0,
            "date": "",
            "results": [],
        }
        self._open_next_conversation(trajectory)
        return trajectory

    def _open_next_conversation(self, trajectory: Trajectory) -> bool:
        """Append the next conversation's system and user turns; False when none is left."""
        state = trajectory.info[STATE_KEY]
        episode: Episode = state["episode"]
        state["conversation"] += 1
        state["turns_in_conversation"] = 0
        i = state["conversation"]
        n_sessions = len(episode.sessions)
        if i < n_sessions:
            session = episode.sessions[i]
            state["date"] = session.date
            user = SESSION_PROMPT.format(date=session.date, transcript=render_transcript(session))
        elif i - n_sessions < len(episode.probes):
            if state["post_sessions"] is None:
                state["post_sessions"] = state["store"]
            probe = episode.probes[i - n_sessions]
            state["store"] = copy.deepcopy(state["post_sessions"])
            state["date"] = probe.date
            user = render_probe(probe)
        else:
            return False
        trajectory.add_message(
            Message.system(system_message(state["store"], state["date"], self.prompt)["content"])
        )
        trajectory.add_message(Message.user(user))
        return True

    def _end_conversation(self, trajectory: Trajectory, reply: str) -> StepOutcome:
        state = trajectory.info[STATE_KEY]
        episode: Episode = state["episode"]
        probe_index = state["conversation"] - len(episode.sessions)
        if probe_index >= 0:
            probe = episode.probes[probe_index]
            result = check_probe(probe, reply, state["store"])
            result.found_abstain = found_abstain(probe, reply, trajectory.messages)
            if self.judge is not None:
                result = self.judge.grade(probe, result, reply)
                result = self.judge.audit(result, reply, _evidence(trajectory.messages))
            state["results"].append(result)
        if self._open_next_conversation(trajectory):
            return StepOutcome(
                trajectory=trajectory, reward=0.0, done=False, truncated=False, info={}
            )
        trajectory.info[COMPLETED_KEY] = True
        trajectory.info["final_response"] = reply
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _finalize_text_response(
        self, trajectory: Trajectory, action: str, *, last_turn: bool
    ) -> StepOutcome:
        return self._end_conversation(trajectory, action)

    def _step_single(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        state = trajectory.info[STATE_KEY]
        state["turns_in_conversation"] += 1
        outcome = super()._step_single(trajectory, action, context)
        over = state["turns_in_conversation"] >= self.max_turns_per_conversation
        if not outcome.done and over and (context or {}).get("tool_calls"):
            # Still calling tools at the per-conversation cap: the conversation ends with no reply.
            return self._end_conversation(trajectory, "")
        return outcome

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        """Only the current conversation: from its system turn on."""
        start = max((i for i, m in enumerate(messages) if m.role == "system"), default=0)
        return engine_view(list(messages)[start:], self.carry_reasoning)

    # --- grading ---------------------------------------------------------------------------------

    def _grade_episode(
        self, trajectory: Trajectory, context: dict[str, Any] | None = None
    ) -> EpisodeGrade:
        state = trajectory.info[STATE_KEY]
        store = state["post_sessions"] if state["post_sessions"] is not None else state["store"]
        reward = episode_reward(state["results"], store, self.weights)
        # `tool_shaping` comes from the base class's `_episode_shaping`; these are the task's own.
        return EpisodeGrade(reward.objective, shaping=reward.shaping)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        state = trajectory.info.get(STATE_KEY) or {}
        results = state.get("results") or []
        for category in {r.category for r in results}:
            scored = [r for r in results if r.category == category and r.passed is not None]
            if scored:
                metrics[f"outcome/{category}"] = sum(r.passed for r in scored) / len(scored)
        store = state.get("post_sessions")
        store = store if store is not None else state.get("store")
        if store is not None:
            metrics["outcome/notes"] = float(len(store.current_notes()))
            metrics["outcome/profile_tokens"] = float(store.profile_tokens())
        metrics["outcome/leaks"] = float(sum(r.leaked for r in results))
        metrics["outcome/unscored"] = float(sum(r.passed is None for r in results))
        if self.judge is not None:
            metrics["judge/spent"] = self.judge.spent  # the run's total so far, in $
            metrics["judge/calls"] = float(self.judge.calls)
            metrics["judge/skipped_over_cap"] = float(self.judge.skipped)
            for name, count in self.judge.flags.items():
                metrics[f"judge/{name}_flags"] = float(count)  # this actor's total so far
        metrics["outcome/invented"] = float(sum(r.invented for r in results))
        metrics["outcome/false_forget"] = float(sum(r.false_forget for r in results))
        metrics["outcome/found_abstain"] = float(sum(r.found_abstain for r in results))
        return metrics


def found_abstain(probe, reply: str, messages: Sequence[Message]) -> bool:
    """Issue #75: an answerable probe whose reply abstains although a memory_search result of the
    current conversation held the answer (memory_agent.overabstain)."""
    if not overabstain.answerable(probe.check):
        return False
    start = max((i for i, m in enumerate(messages) if m.role == "system"), default=0)
    results = [m.content for m in list(messages)[start:]
               if m.role == "tool" and (m.name or "") == "memory_search"]  # fmt: skip
    return overabstain.found(probe.check, results) and parse_final(reply).abstained


def _evidence(messages: Sequence[Message]) -> str:
    """What the model saw in the current conversation: its system turn (the pinned profile) and
    every memory tool result, for the judge's audit."""
    start = max((i for i, m in enumerate(messages) if m.role == "system"), default=0)
    current = list(messages)[start:]
    parts = [m.content for m in current if m.role == "system"]
    parts += [f"[{m.name or 'tool'}] {m.content}" for m in current if m.role == "tool"]
    return "\n".join(parts)


def build(env_config: dict[str, Any]) -> MemoryAgentEnvironment:
    return MemoryAgentEnvironment(**env_config)


def register() -> None:
    from halo.environments.registry import register_environment

    register_environment(ENV_NAME, build, override=True)


def dataset_row(episode: Episode) -> dict[str, str]:
    """One training row: Halo's `prompt` (the id, for logs) and the episode JSON as context."""
    return {"prompt": episode.id, EPISODE_FIELD: json.dumps(episode.model_dump(mode="json"))}
