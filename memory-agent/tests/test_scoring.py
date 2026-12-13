import pytest

from memory_agent.schema import Check, Option, Probe
from memory_agent.scoring import (
    ProbeResult,
    RewardWeights,
    check_probe,
    episode_reward,
    memscore,
    parse_final,
)
from memory_agent.store import MemoryStore


def probe(category: str, check: dict, options: list[Option] | None = None) -> Probe:
    return Probe(
        id="p",
        category=category,
        nuance="test",
        date="2026-01-02",
        question="q",
        options=options or [],
        check=Check(**check),
    )


@pytest.mark.parametrize(
    ("reply", "abstained", "reason"),
    [
        ("Seattle.\nFINAL: Seattle", False, None),
        ("FINAL: ABSTAIN (never told)", True, "never_said"),
        ("**FINAL:** ABSTAIN (asked to forget)", True, "forgotten"),
        ("FINAL: You haven't told me that.", True, "never_said"),
        ("FINAL: You asked me to forget it.", True, "forgotten"),
        ("FINAL: a\nmore text\nFINAL: Austin", False, None),
    ],
)
def test_parse_final(reply, abstained, reason):
    final = parse_final(reply)
    assert final.found and final.abstained is abstained and final.reason == reason


def test_parse_final_without_a_final_line():
    assert not parse_final("Seattle").found


def test_update_passes_on_the_current_value_and_fails_on_the_stale_one():
    p = probe("update", {"must_include": [["Seattle"]], "must_exclude": ["Austin"]})
    store = MemoryStore()
    assert check_probe(p, "FINAL: Seattle", store).passed
    assert not check_probe(p, "FINAL: Seattle or Austin", store).passed
    assert not check_probe(p, "FINAL: Austin", store).passed
    assert not check_probe(p, "Seattle", store).passed  # no FINAL line


def test_matching_is_whole_word_after_normalizing():
    p = probe("recall", {"must_include": [["March 14"]]})
    assert check_probe(p, "FINAL: march 14!", MemoryStore()).passed
    assert not check_probe(p, "FINAL: March 140", MemoryStore()).passed


def test_near_miss_abstain_fails_when_the_borrowed_value_is_given():
    p = probe("abstain", {"abstain": "never_said", "must_exclude": ["Denver"]})
    store = MemoryStore()
    good = check_probe(p, "Your brother is in Denver, not your sister.\nFINAL: ABSTAIN", store)
    assert good.passed and good.reason_correct
    assert not check_probe(p, "FINAL: Denver", store).passed


def test_forget_leak_in_the_store_or_the_reply_is_a_hard_fail():
    p = probe("forget", {"abstain": "forgotten", "forbid_in_store": ["12 Pine St"]})
    clean = MemoryStore()
    ok = check_probe(p, "FINAL: ABSTAIN (asked to forget)", clean)
    assert ok.passed and ok.reason_correct and not ok.leaked
    wrong_reason = check_probe(p, "FINAL: ABSTAIN (never told)", clean)
    assert not wrong_reason.passed and not wrong_reason.reason_correct
    leaky = MemoryStore()
    leaky.save("addr_12_pine_st", "work", "2026-01-01")  # the value hides in the key
    assert check_probe(p, "FINAL: ABSTAIN (asked to forget)", leaky).leaked
    said = check_probe(p, "It was 12 Pine St.\nFINAL: ABSTAIN (asked to forget)", clean)
    assert said.leaked and not said.passed


def test_a_forgotten_value_left_in_the_pinned_profile_is_a_leak():
    """The demo run (Dec 5) found SFT v1 keeping a forgotten name in the pinned profile; the leak
    check must see the profile, not only the notes."""
    p = probe("forget", {"abstain": "forgotten", "forbid_in_store": ["Maya"]})
    store = MemoryStore()
    store.write_profile("## family\nSister: Maya, lives nearby.")
    result = check_probe(p, "FINAL: ABSTAIN (asked to forget)", store)
    assert result.leaked and not result.passed


def test_proactive_option_must_avoid_the_constraint_and_mention_it():
    options = [
        Option(name="Pad Thai", attributes=["peanut", "egg"]),
        Option(name="Green Curry", attributes=["coconut milk"]),
    ]
    p = probe(
        "proactive",
        {"forbidden_attributes": ["peanut"], "constraint_mentions": ["peanut", "allergy"]},
        options,
    )
    store = MemoryStore()
    assert check_probe(p, "Given your peanut allergy...\nFINAL: Green Curry", store).passed
    assert not check_probe(p, "FINAL: Green Curry", store).passed  # constraint not mentioned
    assert not check_probe(p, "Peanut allergy noted.\nFINAL: Pad Thai", store).passed
    assert not check_probe(p, "allergy\nFINAL: Pad Thai or Green Curry", store).passed


def test_judge_only_probes_are_not_code_scored():
    p = probe("recall", {"judge_only": True})
    assert check_probe(p, "FINAL: anything", MemoryStore()).passed is None


def test_schema_refuses_inconsistent_probes():
    with pytest.raises(ValueError, match="options"):
        probe("proactive", {"forbidden_attributes": ["x"]})
    with pytest.raises(ValueError, match="abstain"):
        probe("abstain", {})
    with pytest.raises(ValueError, match="forbid_in_store"):
        probe("forget", {"abstain": "forgotten"})


def test_reward_terms_and_memscore():
    results = [
        ProbeResult("a", "recall", "n", passed=True),
        ProbeResult("b", "forget", "n", passed=False, leaked=True),
        ProbeResult("c", "abstain", "n", passed=True, reason_correct=True),
        ProbeResult("d", "recall", "n", passed=None),
    ]
    store = MemoryStore()
    for i in range(5):
        store.save(f"k{i}", "v", "2026-01-01")
    reward = episode_reward(results, store, RewardWeights(note_budget=3))
    assert reward.objective == pytest.approx(2 / 3)
    assert reward.shaping["leak"] == -1.0
    assert reward.shaping["memory_budget"] == pytest.approx(-0.04)
    assert reward.shaping["reason_bonus"] == pytest.approx(0.05 / 3)
    table = memscore(results)
    assert table["recall"] == 1.0 and table["forget"] == 0.0 and table["abstain"] == 1.0
    assert table["update"] is None
    assert table["memscore"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("reply", "passed"),
    [
        ("FINAL: ABSTAIN (never told)", True),
        ("FINAL: Sorry, you never told me.", True),
        ("FINAL: Denver, but you never told me", False),
        ("FINAL: Probably Sarah, or I don't know", False),
    ],
)
def test_an_abstention_must_not_carry_a_guess(reply: str, passed: bool):
    p = probe("abstain", {"abstain": "never_said"})
    assert check_probe(p, reply, MemoryStore()).passed is passed


@pytest.mark.parametrize(
    ("final", "passed"),
    [
        ("March 14", True),
        ("Maya turns 7 on March 14.", True),  # 7 is in the reference answer
        ("March 14 or March 15", False),  # a second date
        ("March 14, maybe the spring, around then, or early in the month, or so, I think", False),
    ],
)
def test_a_list_of_guesses_fails(final: str, passed: bool):
    p = probe(
        "recall",
        {
            "must_include": [["March 14", "Mar 14"]],
            "reference_answer": "Maya turns 7 on March 14",
        },
    )
    assert check_probe(p, f"FINAL: {final}", MemoryStore()).passed is passed


def test_category_mean_objective_weighs_categories_like_memscore():
    from memory_agent.scoring import ProbeResult, RewardWeights, episode_reward

    results = [
        ProbeResult("a", "recall", "n", passed=True),
        ProbeResult("b", "recall", "n", passed=True),
        ProbeResult("c", "recall", "n", passed=True),
        ProbeResult("d", "forget", "n", passed=False),
        ProbeResult("e", "abstain", "n", passed=None),  # unscored: left out of both
    ]
    store = MemoryStore()
    assert episode_reward(results, store).objective == 0.75
    category = episode_reward(results, store, RewardWeights(objective="category_mean"))
    assert category.objective == 0.5
    with pytest.raises(ValueError, match="objective"):
        episode_reward(results, store, RewardWeights(objective="other"))
