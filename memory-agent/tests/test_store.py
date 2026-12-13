import pytest

from memory_agent.store import PROFILE_TOKEN_HARD_CAP, MemoryStore, ToolRefused
from memory_agent.tools import ToolCall, call_tool


def test_update_keeps_the_old_version_as_superseded():
    store = MemoryStore()
    store.save("home_city", "Lives in Austin.", "2026-04-01")
    store.update("home_city", "Moved to Seattle.", "2026-04-10")
    note = store.notes["home_city"]
    assert [v.text for v in note.versions] == ["Lives in Austin.", "Moved to Seattle."]
    assert note.versions[0].superseded_at == "2026-04-10"
    assert note.current.text == "Moved to Seattle."
    hits = store.search("home city")
    assert [(h.text, h.status) for h in hits] == [
        ("Moved to Seattle.", "current"),
        ("Lives in Austin.", "superseded"),
    ]


def test_save_refuses_an_existing_key_and_update_refuses_a_missing_one():
    store = MemoryStore()
    store.save("pet", "Has a cat named Miso.", "2026-01-01")
    with pytest.raises(ToolRefused, match="memory_update"):
        store.save("pet", "Has a dog.", "2026-01-02")
    with pytest.raises(ToolRefused, match="memory_save"):
        store.update("car", "Drives a Civic.", "2026-01-02")


def test_forget_erases_every_version_and_leaves_a_marker_without_the_value():
    store = MemoryStore()
    store.save("work_address", "Work address is 12 Pine St.", "2026-05-01")
    store.update("work_address", "Work address is 40 Oak Ave.", "2026-05-03")
    store.write_profile("## work\nOffice at 40 Oak Ave.")
    store.forget("work_address", "2026-05-06")
    store.write_profile("## work\n")
    text = store.all_text()
    assert "Pine" not in text and "Oak" not in text
    hits = store.search("work address")
    assert [(h.key, h.status, h.text) for h in hits] == [("work_address", "forgotten", None)]
    assert store.current_notes() == []


def test_a_forgotten_key_can_be_saved_again():
    store = MemoryStore()
    store.save("phone", "555-0142", "2026-05-01")
    store.forget("phone", "2026-05-02")
    store.save("phone", "555-0199", "2026-05-09")
    assert store.notes["phone"].current.text == "555-0199"
    with pytest.raises(ToolRefused):
        store.forget("unknown", "2026-05-09")


def test_search_returns_matches_newest_first_and_skips_non_matches():
    store = MemoryStore()
    store.save("race", "Half marathon in Portland.", "2026-03-05")
    store.save("daughter", "Maya turns 7 on March 14.", "2026-03-02")
    store.save("weather", "Rainy week.", "2026-03-09")
    assert [h.key for h in store.search("marathon Maya")] == ["race", "daughter"]
    assert store.search("the and of") == []


def test_profile_sections_replace_remove_and_respect_the_hard_cap():
    store = MemoryStore()
    store.write_profile("## diet\nSevere peanut allergy.\n## schedule\nNothing before 10 AM.")
    store.write_profile("## schedule\n")
    assert store.profile == {"diet": "Severe peanut allergy."}
    with pytest.raises(ToolRefused, match="must start"):
        store.write_profile("no header here")
    with pytest.raises(ToolRefused, match="cap"):
        store.write_profile("## long\n" + "word " * PROFILE_TOKEN_HARD_CAP)
    assert store.profile == {"diet": "Severe peanut allergy."}


def test_store_round_trips_through_one_json_file(tmp_path):
    store = MemoryStore()
    store.save("city", "Austin", "2026-01-01")
    store.update("city", "Seattle", "2026-02-01")
    store.save("phone", "555", "2026-01-01")
    store.forget("phone", "2026-02-02")
    store.write_profile("## diet\nVegan.")
    path = tmp_path / "user.json"
    store.save_json(path)
    loaded = MemoryStore.load_json(path)
    assert loaded.to_dict() == store.to_dict()
    assert MemoryStore.load_json(tmp_path / "missing.json").to_dict() == MemoryStore().to_dict()


def test_call_tool_turns_refusals_and_bad_arguments_into_error_text():
    store = MemoryStore()
    ok = call_tool(store, ToolCall("memory_save", {"key": "a", "text": "b"}), "2026-01-01")
    assert ok.ok
    for call in (
        ToolCall("memory_save", {"key": "a", "text": "c"}),
        ToolCall("memory_save", {"key": "x"}),
        ToolCall("memory_delete", {"key": "a"}),
    ):
        result = call_tool(store, call, "2026-01-01")
        assert not result.ok and result.output.startswith("Error:")
