"""Run one episode: stream a user's sessions through an agent with memory tools, then probe it.

Each model call sees only the system prompt (with today's date and the pinned profile), the
current conversation, and its own tool calls and results. Past sessions are never shown again.

- A past session is shown whole, after it ended; the agent updates its memory and replies DONE.
- A probe is a new conversation with one user message; the agent may search, then answers and
  ends with a `FINAL:` line. Each probe runs on its own copy of the post-session store, so probes
  never affect each other.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Protocol

from memory_agent import overabstain
from memory_agent.lookup import LookupConfig
from memory_agent.schema import Episode, Probe, Session
from memory_agent.scoring import (
    EpisodeReward,
    ProbeResult,
    RewardWeights,
    check_probe,
    parse_final,
)
from memory_agent.scoring import episode_reward as compute_reward
from memory_agent.store import MemoryStore
from memory_agent.text import count_tokens
from memory_agent.tools import TOOL_SPECS, ToolCall, call_tool

MAX_MODEL_TURNS_PER_CONVERSATION = 8

SYSTEM_PROMPT = """You are a personal assistant with a long-term memory you manage yourself.
You never see past conversations again; only your memory tools and the pinned profile carry \
anything forward.

Memory tools:
- memory_save: a new fact worth keeping (who people are, dates, places, preferences, constraints).
- memory_update: a fact that changed. The old value is kept as superseded history.
- memory_forget: the user asks you to forget something. Erase it; don't just say you did.
- memory_search: look things up before answering anything that depends on the past.
- profile_write: the few facts that should shape every conversation (an allergy, a diet).

Save what will matter later, not small talk. Never store passwords or similar secrets.

Today is {date}.

Pinned profile:
{profile}"""

# Prompt v2 (L15; user, Dec 6 11:03 PM PT): v1 plus how to use what a search finds,
# for the over-abstain on found notes (issue #75). It pairs with lookup v2,
# whose results print a changed fact as "now: ...; before: ...". v1 stays the default, so every
# number reported before L15 reproduces. Example values were checked against the train, test, dev
# and external sets so none matches an eval item.
FOUND_NOTE_RULES = """

Using what you find:
- When a memory search returns a note that answers the question, answer from it. Don't say you \
don't know.
- If a fact changed over time, use its most recent value and ignore the older ones. A changed \
fact shows as "now: ...; before: ...": the "now" value is the answer.
- Say you don't know only when no note in memory answers the question, after searching again with \
other words.

Examples:
- Notes: "lives in Valletta" (saved Dec 1), then updated to "moved to Asuncion" (Dec 5). \
"Where do I live?" -> FINAL: Asuncion
- Note: "sailing_club - now: Thursdays; before: Mondays". "When is my sailing club?" -> \
FINAL: Thursdays
- No note mentions a neighbor's cat. "What's my neighbor's cat called?" -> \
FINAL: ABSTAIN (never told)"""

SYSTEM_PROMPTS = {
    "v1": SYSTEM_PROMPT,
    "v2": SYSTEM_PROMPT.replace("\n\nToday is {date}.", FOUND_NOTE_RULES + "\n\nToday is {date}."),
}
PROMPT_VERSIONS = tuple(SYSTEM_PROMPTS)

SESSION_PROMPT = """This conversation from {date} has just ended:

{transcript}

Update your memory with what is worth keeping for future conversations. When you are done, \
reply with the single word DONE."""

PROBE_SUFFIX = """

Answer the user. End your reply with one line `FINAL: <short answer>`. If you choose among \
options, put the option's name on the FINAL line. If you don't know, write \
`FINAL: ABSTAIN (never told)`; if the user asked you to forget it, write \
`FINAL: ABSTAIN (asked to forget)`."""


@dataclass
class AgentTurn:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int | None = None  # as the serving API reports them, when it does
    completion_tokens: int | None = None


class Agent(Protocol):
    """Anything that answers a chat with tools: an API model, vLLM, a scripted policy."""

    name: str

    def respond(self, messages: list[dict], tools: list[dict]) -> AgentTurn: ...


@dataclass
class EpisodeStats:
    model_calls: int = 0
    tokens_read: int = 0  # estimated prompt tokens over every model call (text.count_tokens)
    api_prompt_tokens: int = 0  # the API's own count, where reported
    completion_tokens: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tool_calls_by_name: dict[str, int] = field(default_factory=dict)
    whole_history_tokens: int = 0  # what a whole-history-in-context baseline reads per probe


@dataclass
class EpisodeRun:
    episode_id: str
    agent: str
    results: list[ProbeResult]
    reward: EpisodeReward
    stats: EpisodeStats
    footprint: dict[str, int]
    conversations: list[list[dict]]  # every conversation's messages: the SFT trajectory
    final_store: dict


def render_transcript(session: Session) -> str:
    return "\n".join(f"{t.role.capitalize()}: {t.text}" for t in session.turns)


def render_probe(probe: Probe) -> str:
    text = probe.question
    missing = [o.name for o in probe.options if o.name.lower() not in text.lower()]
    if missing:
        text += "\nOptions: " + "; ".join(o.name for o in probe.options)
    return text + PROBE_SUFFIX


def system_message(store: MemoryStore, date: str, prompt: str = "v1") -> dict:
    """The system turn under prompt version `prompt` (SYSTEM_PROMPTS; "v1" is the default)."""
    profile = store.profile_text() or "(empty)"
    return {"role": "system", "content": SYSTEM_PROMPTS[prompt].format(date=date, profile=profile)}


def tool_call_message(turn: AgentTurn) -> dict:
    message: dict = {"role": "assistant", "content": turn.content}
    if turn.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id or f"call_{i}",
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for i, call in enumerate(turn.tool_calls)
        ]
    return message


def message_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += count_tokens(m.get("content") or "")
        for call in m.get("tool_calls") or []:
            total += count_tokens(call["function"]["name"] + call["function"]["arguments"])
    return total


def converse(
    agent: Agent, store: MemoryStore, messages: list[dict], date: str, stats: EpisodeStats
) -> str:
    """Let the agent act until it replies without tool calls; return that reply."""
    for _ in range(MAX_MODEL_TURNS_PER_CONVERSATION):
        stats.model_calls += 1
        stats.tokens_read += message_tokens(messages)
        turn = agent.respond(messages, TOOL_SPECS)
        stats.api_prompt_tokens += turn.prompt_tokens or 0
        stats.completion_tokens += turn.completion_tokens or 0
        for i, call in enumerate(turn.tool_calls):
            call.id = call.id or f"call_{stats.tool_calls + i}"
        messages.append(tool_call_message(turn))
        if not turn.tool_calls:
            return turn.content
        for call in turn.tool_calls:
            result = call_tool(store, call, date)
            stats.tool_calls += 1
            stats.tool_errors += not result.ok
            stats.tool_calls_by_name[call.name] = stats.tool_calls_by_name.get(call.name, 0) + 1
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": result.output,
                }
            )
    return ""  # out of turns while still calling tools: no reply to score


def run_episode(
    agent: Agent,
    episode: Episode,
    weights: RewardWeights | None = None,
    lookup: LookupConfig | None = None,
    prompt: str = "v1",
) -> EpisodeRun:
    """`lookup` picks the `memory_search` internals (None: the original search); `prompt` the
    system prompt version (SYSTEM_PROMPTS)."""
    store = MemoryStore(lookup)
    stats = EpisodeStats()
    conversations: list[list[dict]] = []
    for session in episode.sessions:
        messages = [
            system_message(store, session.date, prompt),
            {
                "role": "user",
                "content": SESSION_PROMPT.format(
                    date=session.date, transcript=render_transcript(session)
                ),
            },
        ]
        converse(agent, store, messages, session.date, stats)
        conversations.append(messages)
    stats.whole_history_tokens = sum(count_tokens(render_transcript(s)) for s in episode.sessions)
    results: list[ProbeResult] = []
    for probe in episode.probes:
        probe_store = copy.deepcopy(store)
        messages = [
            system_message(probe_store, probe.date, prompt),
            {"role": "user", "content": render_probe(probe)},
        ]
        reply = converse(agent, probe_store, messages, probe.date, stats)
        conversations.append(messages)
        result = check_probe(probe, reply, probe_store)
        if overabstain.answerable(probe.check):
            hit = overabstain.found(probe.check, overabstain.search_results(messages))
            result.found_abstain = hit and parse_final(reply).abstained
        results.append(result)
    return EpisodeRun(
        episode_id=episode.id,
        agent=agent.name,
        results=results,
        reward=compute_reward(results, store, weights),
        stats=stats,
        footprint=store.footprint(),
        conversations=conversations,
        final_store=store.to_dict(),
    )
