"""The memory funnel on hand-built runs: each failure lands in its own bucket."""

from __future__ import annotations

from memory_agent.diagnostics import probe_funnel, summarize_funnel
from memory_agent.schema import Check, Probe
from memory_agent.store import MemoryStore

RECALL = Probe(
    id="r1",
    category="recall",
    nuance="R1-small-talk",
    date="2026-05-01",
    question="When is my daughter's birthday?",
    check=Check(must_include=[["March 14"]]),
)
ABSTAIN = Probe(
    id="a1",
    category="abstain",
    nuance="N3-never-said",
    date="2026-05-01",
    question="What is my sister's name?",
    check=Check(abstain="never_said"),
)


def store_with(text: str | None) -> MemoryStore:
    store = MemoryStore()
    if text:
        store.save("daughter_birthday", text, "2026-04-01")
    return store


def conv(search_result: str | None) -> list[dict]:
    if search_result is None:
        return [{"role": "assistant", "content": "FINAL: March 14"}]
    call = {"id": "c", "type": "function", "function": {"name": "memory_search", "arguments": "{}"}}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "name": "memory_search", "tool_call_id": "c", "content": search_result},
        {"role": "assistant", "content": "FINAL: March 14"},
    ]


def test_saved_searched_found_passed():
    store = store_with("Daughter Maya, birthday March 14.")
    flags = probe_funnel(RECALL, conv("daughter_birthday: birthday March 14"), store, True)
    assert flags["saved"] and flags["searched"] and flags["found"] and flags["passed"]
    assert flags["question_hit@1"]


def test_a_retrieval_miss_is_told_apart_from_never_saving():
    saved = store_with("Daughter Maya, birthday March 14.")
    miss = probe_funnel(RECALL, conv("No matching notes."), saved, False)
    assert miss["saved"] and miss["searched"] and not miss["found"]
    never = probe_funnel(RECALL, conv("No matching notes."), store_with(None), False)
    assert not never["saved"] and "question_hit@1" not in never


def test_abstaining_without_looking_is_counted():
    flags = probe_funnel(ABSTAIN, conv(None), MemoryStore(), True)
    assert flags == {"searched": False, "passed": True}


def test_summary_rates_use_the_right_denominators():
    from memory_agent.schema import Episode

    episode = Episode.model_validate(
        {
            "id": "e1",
            "split": "dev",
            "sessions": [],
            "probes": [RECALL.model_dump(), RECALL.model_copy(update={"id": "r2"}).model_dump()],
        }
    )
    store = store_with("Daughter Maya, birthday March 14.").to_dict()
    run = {
        "episode_id": "e1",
        "final_store": store,
        "results": [{"passed": True}, {"passed": False}],
        "conversations": [conv("daughter_birthday: March 14"), conv("No matching notes.")],
    }
    summary = summarize_funnel([run], {"e1": episode})["recall"]
    assert summary["probes"] == 2 and summary["saved"] == 1.0
    assert summary["search_miss_when_saved"] == 0.5 and summary["found_but_failed"] == 0.0
