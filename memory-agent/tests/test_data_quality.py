"""Data-quality audit: label checks against inserted text and SFT tool-call validation."""

import json

from guardrails import data_quality
from memory_agent.tools import TOOL_SPECS


def _check(**kw):
    base = {
        "must_include": [],
        "must_exclude": [],
        "abstain": None,
        "forbid_in_store": [],
        "forbidden_attributes": [],
        "constraint_mentions": [],
        "judge_only": False,
        "reference_answer": None,
    }
    return base | kw


def _overlay_row(user_text, probe_check, nuance="N5-correction", category="update"):
    return {
        "id": f"cm-x:{nuance}",
        "episode_id": "cm-x",
        "nuance": nuance,
        "insertions": [
            {
                "session_index": 0,
                "position": 0.5,
                "turns": [{"role": "user", "text": user_text, "inserted": True}],
                "must_keep": ["tax appointment"],
            }
        ],
        "probes": [
            {
                "id": "p",
                "category": category,
                "nuance": nuance,
                "date": "2026-01-01",
                "question": "?",
                "options": [],
                "check": probe_check,
            }
        ],
        "generated_with": [],
    }


def _labels(rows):
    build = {"episodes": {}, "overlay": {"train": rows}}
    return {c["check"]: c["fail"] for c in data_quality.label_section(build)["checks"]}


def test_labels_pass_when_gold_and_stale_values_are_in_the_text():
    row = _overlay_row(
        "My tax appointment was January 2, but actually it's January 5.",
        _check(must_include=[["January 5", "Jan 5"]], must_exclude=["January 2"]),
    )
    fails = _labels([row])
    assert fails["gold answer is in the inserted text"] == 0
    assert fails["stale or decoy value is in the inserted text"] == 0
    assert fails["must_keep phrase survives rewording"] == 0


def test_labels_catch_a_reworded_line_that_lost_its_gold_and_phrase():
    row = _overlay_row(
        "My dentist visit moved to next week.",
        _check(must_include=[["January 5"]], must_exclude=["January 2"]),
    )
    fails = _labels([row])
    assert fails["gold answer is in the inserted text"] == 1
    assert fails["stale or decoy value is in the inserted text"] == 1
    assert fails["must_keep phrase survives rewording"] == 1


def test_forbidden_value_needs_only_one_variant_in_the_text():
    ok = _overlay_row(
        "My phone number is 555-0120.",
        _check(forbid_in_store=["555-0120", "5550120"], abstain="forgotten"),
        nuance="N2-forget",
        category="forget",
    )
    missing = _overlay_row(
        "Please forget my phone number.",
        _check(forbid_in_store=["555-0120", "5550120"], abstain="forgotten"),
        nuance="N2-forget",
        category="forget",
    )
    assert _labels([ok])["forbidden value is in the inserted text"] == 0
    assert _labels([missing])["forbidden value is in the inserted text"] == 1


def _call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def _sft_row(messages, probe_id=None):
    return {
        "id": "cm-x:0",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        + messages,
        "tools": TOOL_SPECS,
        "episode_id": "cm-x",
        "objective": 1.0,
        "probe_id": probe_id,
        "category": None,
        "generated_with": ["openai/gpt-oss-120b"],
    }


def test_tool_calls_valid_row_has_no_errors():
    row = _sft_row(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call("a", "memory_save", json.dumps({"key": "k", "text": "t"}))],
            },
            {"role": "tool", "tool_call_id": "a", "name": "memory_save", "content": "Saved 'k'."},
            {"role": "assistant", "content": "DONE"},
        ]
    )
    res = data_quality.tool_call_section([row])
    assert res["errors"] == {}
    assert res["endings"] == {"session: ends with DONE": 1}


def test_tool_calls_catch_bad_arguments_unpaired_calls_and_a_cut_off_end():
    row = _sft_row(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _call("a", "memory_save", json.dumps({"key": "k", "extra": "x"})),
                    _call("b", "memory_search", "{not json"),
                    _call("c", "memory_delete_all", "{}"),
                ],
            },
            {"role": "tool", "tool_call_id": "a", "name": "memory_save", "content": "Saved."},
        ],
        probe_id="n1",
    )
    errors = data_quality.tool_call_section([row])["errors"]
    assert errors["schema: missing"]["count"] == 1
    assert errors["schema: extra"]["count"] == 1
    assert errors["arguments not JSON"]["count"] == 1
    assert errors["unknown tool"]["count"] == 1
    assert errors["call without a result"]["count"] == 1
