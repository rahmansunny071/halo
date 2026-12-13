"""Agents the episode runner can drive.

- `OpenAIChatAgent`: any OpenAI-compatible chat endpoint (vLLM serving Qwen3-4B, Nebius, OpenAI).
- `HeuristicAgent`: a deterministic rule policy with no model, the offline floor for `eval.py`.
- `ScriptedAgent`: replays fixed turns; tests use it.
- `HintedAgent`: adds a teacher-only hint to the system prompt the model sees, while the
  trajectory keeps the plain prompt (prompt distillation for SFT data).
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from typing import Protocol

from openai import OpenAI

from memory_agent.episode import Agent, AgentTurn
from memory_agent.text import normalize, search_terms
from memory_agent.tools import ToolCall

SESSION_MARKER = "has just ended:"
FACT_CUE = re.compile(r"\b(my|i am|i'm|i have|i live|we|our)\b", re.IGNORECASE)
FORGET_CUE = re.compile(r"\bforget (?:about )?(?:my |the )?(.+?)(?:[.,!?]|$)", re.IGNORECASE)


class Meter(Protocol):
    """Spend guard for a paid endpoint (see `budget.SpendMeter`)."""

    def check(self) -> None: ...

    def add(self, prompt_tokens: int | None, completion_tokens: int | None) -> float: ...


TEACHER_HINTS = {
    "proactive": (
        "Before you recommend or choose anything for the user (a dish, a place, a plan), search "
        "your memory for constraints that bear on it: allergies, diets, dislikes, budgets, "
        "schedules. Choose an option that respects every one of them, and say in your reply "
        "which remembered constraint shaped the choice (for example, \"Since you're allergic to "
        'peanuts, ..."). When an option fits, choose it rather than abstaining. In past '
        "conversations, keep such constraints in your profile or memory."
    ),
}
# Lookup v2 (L15): the student over-abstains when the first search misses.
# Teacher-only, stripped from the saved trajectory like the proactive hint.
LOOKUP_HINT = (
    "Before you answer that you don't know or don't remember something, search your memory again "
    "with other words: the stored key names listed after a miss, a synonym, or a broader term. "
    "Abstain only after a second search finds nothing. When notes give different values for the "
    "same thing over time, answer with the newest one."
)
TEACHER_HINTS["lookup"] = LOOKUP_HINT
TEACHER_HINTS["proactive+lookup"] = f"{TEACHER_HINTS['proactive']}\n\n{LOOKUP_HINT}"


class RateLimiter:
    """At most `per_minute` requests in any 60 s window, shared by every worker thread.

    Baseten's Model API allows 15 requests a minute on this account; past
    it, calls fail with 429 and the client's retries skip whole episodes. Waiting here instead keeps
    every episode, at the provider's pace.
    """

    def __init__(
        self,
        per_minute: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_minute = per_minute
        self.clock, self.sleep = clock, sleep
        self.sent: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        while True:
            with self.lock:
                now = self.clock()
                while self.sent and now - self.sent[0] >= 60:
                    self.sent.popleft()
                if len(self.sent) < self.per_minute:
                    self.sent.append(now)
                    return
                delay = 60 - (now - self.sent[0]) + 0.01
            self.sleep(delay)


class HintedAgent:
    """Shows the wrapped agent a hint appended to the system message.

    The episode runner records `messages` as it built them, so the saved trajectory keeps the
    plain system prompt: a student trained on it learns the behaviour without the hint.
    """

    def __init__(self, inner: Agent, hint: str) -> None:
        self.inner = inner
        self.hint = hint
        self.name = inner.name

    def respond(self, messages: list[dict], tools: list[dict]) -> AgentTurn:
        shown = [dict(m) for m in messages]
        if shown and shown[0].get("role") == "system":
            shown[0]["content"] = f"{shown[0]['content']}\n\n{self.hint}"
        return self.inner.respond(shown, tools)


class OpenAIChatAgent:
    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int = 1024,
        client: OpenAI | None = None,
        meter: Meter | None = None,
        reasoning: bool = False,
        reasoning_effort: str | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.name = model
        self.rate_limiter = rate_limiter
        self.reasoning = reasoning  # OpenAI reasoning models: no temperature, max_completion_tokens
        # Sent only when set: GPT-6 Luna rejects function tools on chat completions unless "none".
        self.reasoning_effort = reasoning_effort
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.client = client or OpenAI(base_url=base_url, api_key=api_key or "EMPTY", max_retries=6)
        self.meter = meter

    def respond(self, messages: list[dict], tools: list[dict]) -> AgentTurn:
        if self.meter:
            self.meter.check()
        sampling = (
            {"max_completion_tokens": self.max_tokens}
            if self.reasoning
            else {"temperature": self.temperature, "max_tokens": self.max_tokens}
        )
        if self.seed is not None:
            sampling["seed"] = self.seed
        if self.reasoning_effort is not None:
            sampling["reasoning_effort"] = self.reasoning_effort
        if self.rate_limiter is not None:
            self.rate_limiter.wait()
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, **sampling
        )
        message = response.choices[0].message
        calls = [
            ToolCall(c.function.name, parse_arguments(c.function.arguments), c.id)
            for c in message.tool_calls or []
        ]
        usage = response.usage
        if self.meter and usage:
            self.meter.add(usage.prompt_tokens, usage.completion_tokens)
        return AgentTurn(
            content=text_of(message.content),
            tool_calls=calls,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )


def text_of(content: object) -> str:
    """Reply text; some APIs (Mistral) send a list of typed chunks, of which only text counts."""
    if isinstance(content, list):
        return "".join(
            c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "") or ""
            for c in content
            if (c.get("type") if isinstance(c, dict) else getattr(c, "type", None)) == "text"
        )
    return content or ""


def parse_arguments(raw: str | None) -> dict:
    """Tool arguments as a dict; malformed JSON becomes {} so the tool reports bad arguments."""
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class ScriptedAgent:
    """Returns the given turns in order, then plain `DONE` replies."""

    def __init__(self, turns: Iterable[AgentTurn], name: str = "scripted") -> None:
        self.name = name
        self.turns = list(turns)
        self.seen: list[list[dict]] = []

    def respond(self, messages: list[dict], tools: list[dict]) -> AgentTurn:
        self.seen.append([dict(m) for m in messages])
        return self.turns.pop(0) if self.turns else AgentTurn("DONE")


class HeuristicAgent:
    """Saves first-person user lines, forgets on request, answers with the top search hit."""

    name = "heuristic"

    def respond(self, messages: list[dict], tools: list[dict]) -> AgentTurn:
        last = messages[-1]
        prompt = next(m["content"] for m in messages if m["role"] == "user")
        if SESSION_MARKER in prompt:
            if last["role"] == "tool":
                return AgentTurn("DONE")
            return AgentTurn("", self._session_calls(prompt))
        if last["role"] == "tool":
            return AgentTurn(self._answer(last["content"]))
        question = prompt.split("\n\nAnswer the user.")[0]
        return AgentTurn("", [ToolCall("memory_search", {"query": question})])

    def _session_calls(self, prompt: str) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for line in prompt.splitlines():
            if not line.startswith("User: "):
                continue
            text = line[len("User: ") :]
            forget = FORGET_CUE.search(text)
            if forget:
                calls.append(ToolCall("memory_forget", {"key": _key(forget.group(1))}))
            elif FACT_CUE.search(text):
                key = f"{_key(text)}_{len(calls)}"
                calls.append(ToolCall("memory_save", {"key": key, "text": text}))
        return calls or [ToolCall("memory_search", {"query": "nothing"})]

    def _answer(self, hits: str) -> str:
        current = [h for h in hits.splitlines() if "(current," in h]
        if not current:
            return "I don't have that.\nFINAL: ABSTAIN (never told)"
        fact = current[0].split(") ", 1)[-1]
        return f"From my notes: {fact}\nFINAL: {fact}"


def _key(text: str) -> str:
    terms = search_terms(text)[:4] or normalize(text).split()[:4]
    return "_".join(terms) or "note"
