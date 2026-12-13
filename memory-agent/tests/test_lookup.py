"""Lookup v2: the original search is unchanged, and each v2 piece does what it claims."""

from __future__ import annotations

import json

import pytest

from memory_agent import lookup
from memory_agent.lookup import (
    ORIGINAL,
    LookupConfig,
    format_history,
    lookup_text,
    rank,
    set_embedder,
    stem,
)
from memory_agent.lookup_bench import build_bench, headline, score
from memory_agent.schema import Check, Episode, Probe, Session, Turn
from memory_agent.store import MemoryStore, format_hits
from memory_agent.tools import ToolCall, call_tool
from tests.lookup_parity import FIXTURE, build


def _store(lookup_cfg: LookupConfig | None = None) -> MemoryStore:
    store = MemoryStore(lookup_cfg)
    store.save("current_company", "User works at Granite Logistics.", "2026-01-02")
    store.save("location", "User lives in El Paso.", "2026-01-03")
    store.update("location", "User moved to Denver.", "2026-02-01")
    store.save("car", "User drives a Honda Civic.", "2026-01-04")
    store.save("car_purchase", "User sold the old car and bought a Fiat 500.", "2026-03-01")
    store.save("sister_location", "User's sister lives in Charleston.", "2026-01-05")
    store.save("pet", "User has a cat named Miso.", "2026-01-06")
    return store


QUERIES = ["work", "works company", "car", "where live", "sister", "Denver", "nothing here", ""]


@pytest.mark.parametrize("query", QUERIES)
def test_original_config_reproduces_the_store_search(query):
    store = _store()
    expected = [(h.key, h.text, h.status, h.score) for h in store.search(query)]
    got = [(h.key, h.text, h.status, h.score) for h in rank(store, query, ORIGINAL)]
    assert got == expected
    assert lookup_text(store, query, ORIGINAL) == format_hits(store.search(query))


def test_tool_uses_the_store_lookup_and_defaults_to_original():
    original = call_tool(_store(), ToolCall("memory_search", {"query": "work"}), "2026-04-01")
    assert original.output == "No matching notes."  # "work" never meets "works" unstemmed
    stemmed = call_tool(
        _store(lookup.get("a-stem")), ToolCall("memory_search", {"query": "work"}), "2026-04-01"
    )
    assert "Granite Logistics" in stemmed.output


def test_stem_joins_word_forms():
    assert stem("work") == stem("works") == stem("working") == stem("worked")
    assert stem("live") == stem("lives") == stem("lived")
    assert stem("city") == stem("cities")
    assert stem("class") == "class"  # "ss" is not a plural


def test_fill_tops_up_with_the_newest_current_notes_only_on_a_miss():
    store = _store()
    miss_fill = LookupConfig(stem=True, fill=3, fill_on_miss_only=True)
    filled = rank(store, "nothing here", miss_fill)
    assert [h.key for h in filled] == ["car_purchase", "location", "pet"]
    assert all(h.status == "current" for h in filled)
    one_hit = rank(store, "cat", miss_fill)
    assert [h.key for h in one_hit] == ["pet"]
    always = rank(store, "cat", LookupConfig(stem=True, fill=3))
    assert len(always) == 3 and always[0].key == "car_purchase"


def test_coverage_drops_notes_that_match_only_a_common_word():
    store = _store()
    plain = {h.key for h in rank(store, "aunt lives", LookupConfig(stem=True))}
    assert "sister_location" in plain
    covered = {h.key for h in rank(store, "aunt lives", LookupConfig(stem=True, min_coverage=0.5))}
    assert "sister_location" not in covered


def test_keys_on_miss_lists_current_keys():
    text = lookup_text(_store(), "nothing here", LookupConfig(keys_on_miss=True))
    assert text.startswith("No matching notes. Saved keys: ")
    assert "car_purchase" in text and "location" in text
    assert lookup_text(MemoryStore(), "x", LookupConfig(keys_on_miss=True)) == "No matching notes."


def test_history_shows_now_and_before_and_groups_keys_that_share_a_word():
    store = _store()
    text = format_history(store, rank(store, "car location", LookupConfig(stem=True)))
    lines = text.splitlines()
    loc = next(line for line in lines if line.startswith("- [location]"))
    assert loc.index("now: User moved to Denver") < loc.index("Before: User lives in El Paso")
    assert "replaced 2026-02-01" in loc
    car_lines = [i for i, line in enumerate(lines) if line.startswith(("- [car]", "- [car_p"))]
    assert car_lines[1] == car_lines[0] + 1  # side by side
    assert lines[car_lines[0]].startswith("- [car_purchase]")  # newest of the topic first
    assert lines[-1].startswith("(Notes on the same topic")


def test_embed_needs_an_embedder_and_finds_a_synonym():
    store = _store()
    cfg = LookupConfig(stem=True, embed=1.0, embed_floor=0.5)
    set_embedder(None)
    with pytest.raises(RuntimeError, match="needs an embedder"):
        rank(store, "city", cfg)

    def fake(texts):  # "city" sits next to notes about where the user lives
        return [
            [1.0, 0.0] if ("city" in t or "lives" in t or "moved" in t) else [0.0, 1.0]
            for t in texts
        ]

    set_embedder(fake)
    try:
        keys = [h.key for h in rank(store, "city", cfg)]
    finally:
        set_embedder(None)
    assert "location" in keys and "sister_location" in keys and "pet" not in keys
    assert not rank(store, "city", LookupConfig(stem=True))


def _episode() -> Episode:
    session = Session(id="s1", date="2026-01-01", turns=[Turn(role="user", text="hi")])
    probes = [
        Probe(
            id="p1",
            category="update",
            nuance="N1-new-value",
            date="2026-04-01",
            question="Where do I work?",
            check=Check(must_include=[["Granite Logistics"]]),
        ),
        Probe(
            id="p2",
            category="abstain",
            nuance="N5-never-said",
            date="2026-04-01",
            question="Where does my aunt live?",
            check=Check(abstain="never_said", must_exclude=["Charleston"]),
        ),
    ]
    return Episode(id="e1", split="test", sessions=[session], probes=probes)


def _run(store: MemoryStore, queries: list[str]) -> dict:
    conversations = [[]]
    for q in queries:
        call = {"function": {"name": "memory_search", "arguments": {"query": q}}}
        out = lookup_text(store, q, ORIGINAL)
        conversations.append(
            [
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "name": "memory_search", "content": out},
            ]
        )
    return {
        "episode_id": "e1",
        "final_store": store.to_dict(),
        "results": [{"passed": False}, {"passed": True}],
        "conversations": conversations,
    }


def test_bench_replays_recorded_output_and_scores_found():
    store = _store()
    bench = build_bench([("m", _run(store, ["work", "aunt live"]))], {"e1": _episode()})
    assert [c.category for c in bench.cases] == ["update", "abstain"]
    original = score(bench, ORIGINAL)
    assert original["update"]["replay_match"] == 1.0
    assert original["update"]["found"] == 0.0
    assert original["abstain"]["false_hit"] == 0.0
    stemmed = score(bench, LookupConfig(name="s", stem=True))
    assert stemmed["update"]["found"] == 1.0 and stemmed["update"]["hit@1"] == 1.0
    assert stemmed["abstain"]["false_hit"] == 1.0  # "live" now meets "lives": a distractor shown
    assert headline(stemmed)["found"] == 1.0
    question_view = score(bench, LookupConfig(name="s", stem=True), "question")
    assert question_view["update"]["found"] == 1.0  # the question "Where do I work?" as the query


def test_demo_parity_fixture_is_current():
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == build(), (
        "stale demo parity fixture: run `python -m tests.lookup_parity`"
    )
