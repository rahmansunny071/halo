import json

import sft_clean
from memory_agent.tools import TOOL_SPECS


def _row(rid: str, messages: list[dict], probe: str | None = "p1") -> dict:
    return {
        "id": rid,
        "messages": messages,
        "tools": TOOL_SPECS,
        "episode_id": rid.split(":")[0],
        "objective": 1.0,
        "probe_id": probe,
        "category": "abstain" if probe else None,
        "generated_with": ["openai/gpt-oss-120b"],
    }


def _call(name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c0",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


USER = {"role": "user", "content": "q"}
TOOL = {
    "role": "tool",
    "tool_call_id": "c0",
    "name": "memory_search",
    "content": "No matching notes.",
}


def test_drops_each_broken_kind_and_caps_repeats() -> None:
    ok = [
        USER,
        _call("memory_search", {"query": "plate"}),
        TOOL,
        {"role": "assistant", "content": "I don't know.\nFINAL: ABSTAIN (never told)"},
    ]
    rows = [
        _row("a:1", ok),
        _row("b:1", ok),
        _row("c:1", ok),
        _row("d:1", ok),  # fourth copy: a repeat
        _row("e:1", [USER, _call("memory_search", {"query": "x"}), TOOL]),  # no reply
        _row("f:1", [USER, {"role": "assistant", "content": "I think it's 5."}]),  # no FINAL
        _row("g:1", [USER, _call("memory_search", {"query": " "}), TOOL, ok[-1]]),  # empty query
        _row("h:0", [USER, {"role": "assistant", "content": "DONE"}], probe=None),  # session
    ]
    kept, dropped = sft_clean.clean(rows, keep_repeats=3)
    assert [r["id"] for r in kept] == ["a:1", "b:1", "c:1", "h:0"]
    assert dropped == {
        "repeat": 1,
        "ends on a tool result": 1,
        "probe without a FINAL line": 1,
        "bad tool call": 1,
    }
