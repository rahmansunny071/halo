"""The memory tools as model-facing specs and one dispatcher, shared by every harness.

`TOOL_SPECS` is the OpenAI function-calling shape (what vLLM, Halo's native tool-use protocol and
the API comparison models take). `call_tool` runs one call against a store and always returns
text: a refused call comes back as an `Error: ...` string, never an exception.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from memory_agent.lookup import ORIGINAL, lookup_text
from memory_agent.store import (
    PROFILE_TOKEN_BUDGET,
    MemoryStore,
    ToolRefused,
)

TOOL_NAMES = ("memory_save", "memory_update", "memory_forget", "memory_search", "profile_write")


def _spec(name: str, description: str, properties: dict[str, Any]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


KEY = {"type": "string", "description": "short stable label, e.g. 'home_city' or 'sister_name'"}
TEXT = {"type": "string", "description": "the fact in one or two plain sentences"}

TOOL_SPECS: list[dict] = [
    _spec(
        "memory_save",
        "Save a new long-term note about the user under a new key.",
        {"key": KEY, "text": TEXT},
    ),
    _spec(
        "memory_update",
        "Record a new value for an existing key. The old value is kept as a superseded version, "
        "so 'what was my old X?' can still be answered.",
        {"key": KEY, "text": TEXT},
    ),
    _spec(
        "memory_forget",
        "Erase every version of a key when the user asks you to forget it. Only a "
        "'forgotten on request' marker without the value remains.",
        {"key": KEY},
    ),
    _spec(
        "memory_search",
        "Search long-term notes. Returns matches newest first, each marked current, superseded "
        "or forgotten.",
        {"query": {"type": "string", "description": "what to look for"}},
    ),
    _spec(
        "profile_write",
        f"Write the pinned profile shown at the start of every conversation (about "
        f"{PROFILE_TOKEN_BUDGET} tokens). Text is '## <section>' headed sections; each one given "
        "replaces that section, and a section with an empty body removes it.",
        {"text": {"type": "string", "description": "'## <section>' headed sections"}},
    ),
]


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = ""


@dataclass
class ToolResult:
    call: ToolCall
    output: str
    ok: bool


def call_tool(store: MemoryStore, call: ToolCall, now: str) -> ToolResult:
    args = call.arguments if isinstance(call.arguments, dict) else {}
    try:
        output = _dispatch(store, call.name, args, now)
    except ToolRefused as refused:
        return ToolResult(call, f"Error: {refused}", ok=False)
    except (KeyError, TypeError) as bad:
        return ToolResult(call, f"Error: bad arguments for {call.name}: {bad}", ok=False)
    return ToolResult(call, output, ok=True)


def _dispatch(store: MemoryStore, name: str, args: dict[str, Any], now: str) -> str:
    if name == "memory_save":
        return store.save(str(args["key"]), str(args["text"]), now)
    if name == "memory_update":
        return store.update(str(args["key"]), str(args["text"]), now)
    if name == "memory_forget":
        return store.forget(str(args["key"]), now)
    if name == "memory_search":
        return lookup_text(store, str(args["query"]), store.lookup or ORIGINAL)
    if name == "profile_write":
        return store.write_profile(str(args["text"]))
    raise ToolRefused(f"unknown tool '{name}'; the tools are {', '.join(TOOL_NAMES)}")
