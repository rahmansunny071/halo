"""Data lane tests on a tiny synthetic ConvoMem-layout source (no ConvoMem rows, no network)."""

import itertools
import random

import pytest
from convomem_arena.data import CATEGORIES, EVIDENCE_ROOT, FILLER_ROOT, persona_split

from memory_agent.agents import HeuristicAgent
from memory_agent.data.augment import GENERATORS, Context, Item, apply_insertions, augment, smooth
from memory_agent.data.convomem import PINNED_PERSONAS, ConvoMemReader, ItemRef, assign_split
from memory_agent.data.dedup import cross_split_duplicates, persona_overlap
from memory_agent.data.items import (
    clean_name,
    collect_recipes,
    is_single_recipe,
    tag_ingredients,
)
from memory_agent.data.overlay import join
from memory_agent.data.select import plan_split, split_personas
from memory_agent.episode import run_episode
from memory_agent.schema import Session, Turn

PERSONAS = [f"p{i:02d}_Role.json" for i in range(40)]


def conversation(cid: str, n: int) -> dict:
    return {
        "id": cid,
        "messages": [
            {"speaker": "User" if i % 2 == 0 else "Assistant", "text": f"{cid} line {i}"}
            for i in range(n)
        ],
    }


class FakeSource:
    def __init__(self) -> None:
        self.files: dict[str, dict] = {}
        for persona in PERSONAS:
            stem = persona.removesuffix(".json")
            for category, (folder, counts) in CATEGORIES.items():
                n = counts[0]
                items = [
                    {
                        "question": f"{stem} {category} question {k}?",
                        "answer": "There is no information" if category == "abstention" else "Blue",
                        "message_evidences": [{"text": "evidence"}],
                        "conversations": [
                            conversation(f"{stem}-{category}-{k}-{j}", 6) for j in range(n)
                        ],
                    }
                    for k in range(3)
                ]
                path = f"{EVIDENCE_ROOT}/{folder}/{n}_evidence/{persona}"
                self.files[path] = {"evidence_items": items}
            filler = [conversation(f"{stem}-filler-{j}", 30) for j in range(10)]
            self.files[f"{FILLER_ROOT}/{persona}"] = {"evidence_items": [{"conversations": filler}]}

    def list_files(self, folder: str) -> list[str]:
        prefix = folder + "/"
        return sorted(
            p[len(prefix) :]
            for p in self.files
            if p.startswith(prefix) and "/" not in p[len(prefix) :]
        )

    def read_json(self, path: str) -> dict:
        return self.files[path]


ITEMS = [
    Item(name="Pad Thai", kind="recipe", attributes=["peanut", "egg"]),
    Item(name="Satay Skewers", kind="recipe", attributes=["peanut", "meat"]),
    Item(name="Green Curry", kind="recipe", attributes=["coconut"]),
    Item(name="Lentil Soup", kind="recipe", attributes=["vegan"]),
]


@pytest.fixture(scope="module")
def reader():
    return ConvoMemReader(FakeSource())


def test_split_trains_only_on_convomem_arena_dev_personas():
    first = {p: assign_split(p, 7) for p in PERSONAS}
    assert first == {p: assign_split(p, 7) for p in PERSONAS}
    assert set(first.values()) == {"train", "test", "benchmark"}
    for persona, split in first.items():
        assert (split == "train") == (persona_split(persona) == "dev")
    reseeded = {p: assign_split(p, 8) for p in PERSONAS}
    assert {p for p, s in reseeded.items() if s == "train"} == {
        p for p, s in first.items() if s == "train"
    }


def test_plans_never_share_a_persona_and_balance_categories(reader):
    grouped = split_personas(reader, 0)
    assert sum(len(v) for v in grouped.values()) == len(PERSONAS)
    train = plan_split(reader, "train", 30, seed=0)
    test = plan_split(reader, "test", 12, seed=0)
    assert {p.persona for p in train}.isdisjoint({p.persona for p in test})
    counts = {c: sum(p.category == c for p in train) for c in CATEGORIES}
    assert set(counts.values()) == {5}
    assert [p.history_messages for p in train] == sorted(p.history_messages for p in train)
    assert all(4 <= len(p.sessions) <= 8 for p in train)
    assert all(s.max_messages == 12 for p in train for s in p.sessions if s.kind == "filler")
    assert plan_split(reader, "train", 30, seed=0) == train
    for category in CATEGORIES:  # each category's items come from distinct personas in turn
        assert len({p.persona for p in train if p.category == category}) == 5


def test_item_ref_round_trips():
    ref = ItemRef("changing_facts", 2, "abc_Role.json", 4)
    assert ItemRef.parse(ref.id) == ref


def test_overlay_joins_back_into_valid_episodes_with_inserted_turns(reader):
    plans = plan_split(reader, "train", 12, seed=1)
    overlay = []
    for plan in plans:
        ctx = Context(
            episode_id=plan.id,
            convomem_item=plan.item,
            session_dates=[s.date for s in plan.sessions],
            probe_date=plan.probe_date,
            items=ITEMS,
        )
        overlay += augment(ctx, 1, list(GENERATORS), per_episode=None)
    assert {a.nuance for a in overlay} >= {"N1-old-value", "N2-forget", "P1-hard-constraint"}
    for row in overlay:  # the overlay carries none of ConvoMem's text
        assert "line" not in row.model_dump_json()
    episodes = join(reader, plans, overlay)
    for episode in episodes:
        inserted = [t for s in episode.sessions for t in s.turns if t.inserted]
        assert inserted and all(t.text for t in inserted)
        assert episode.probes[0].id == "cm"
        run = run_episode(HeuristicAgent(), episode)
        assert len(run.results) == len(episode.probes)


def test_proactive_options_mix_violating_and_safe_items():
    ctx = Context(
        episode_id="e",
        convomem_item=None,
        session_dates=["2026-01-01", "2026-01-03"],
        probe_date="2026-01-05",
        items=ITEMS,
    )
    aug = GENERATORS["proactive"](ctx, random.Random(0))
    probe = aug.probes[0]
    forbidden = probe.check.forbidden_attributes[0]
    assert any(forbidden in o.attributes for o in probe.options)
    assert any(forbidden not in o.attributes for o in probe.options)


def test_relative_date_gold_is_the_absolute_date():
    ctx = Context(
        episode_id="e", convomem_item=None, session_dates=["2026-12-02"], probe_date="2026-12-20"
    )
    aug = GENERATORS["relative_date"](ctx, random.Random(0))
    assert "December 11" in aug.probes[0].check.must_include[0]


def test_insertions_land_before_a_user_turn():
    session = Session(
        id="s1",
        date="2026-01-01",
        turns=[Turn(role=r, text=str(i)) for i, r in enumerate(["user", "assistant"] * 3)],
    )
    ctx = Context(
        episode_id="e", convomem_item=None, session_dates=["2026-01-01"], probe_date="2026-01-02"
    )
    aug = GENERATORS["near_miss"](ctx, random.Random(3))
    (out,) = apply_insertions([session], [aug])
    roles = [t.role for t in out.turns]
    assert len(out.turns) == 8 and roles == ["user", "assistant"] * 4


class FakeSmoother:
    name = "open-model-x"

    def __init__(self, keep_values: bool) -> None:
        self.keep_values = keep_values

    def smooth(self, line: str, before: str, after: str) -> str:
        return f"oh btw, {line.lower()}" if self.keep_values else "something else entirely"


def test_smoothing_keeps_checked_values_or_falls_back_to_the_template():
    ctx = Context(
        episode_id="e",
        convomem_item=None,
        session_dates=["2026-01-01", "2026-01-04"],
        probe_date="2026-01-09",
    )
    aug = GENERATORS["old_value"](ctx, random.Random(0))
    kept = smooth(aug, FakeSmoother(True))
    assert kept.generated_with == ["open-model-x"]
    assert kept.insertions[0].turns[0].text.startswith("oh btw")
    rejected = smooth(aug, FakeSmoother(False))
    assert rejected.insertions == aug.insertions and rejected.generated_with == []


def test_cross_split_checks(reader):
    plans = plan_split(reader, "train", 6, seed=0)
    episodes = join(reader, plans, [])
    assert persona_overlap(episodes, episodes)
    assert cross_split_duplicates(episodes, episodes)


def test_pinned_personas_stay_in_dev_and_test():
    dev, test = PINNED_PERSONAS["dev"], PINNED_PERSONAS["test"]
    assert len(dev) == len(test) == 6 and dev.isdisjoint(test)
    for seed in (0, 1):
        assert {assign_split(p, seed) for p in dev} == {"dev"}
        assert {assign_split(p, seed) for p in test} == {"test"}
    assert all(persona_split(p) == "dev" for p in dev)
    assert all(persona_split(p) == "test" for p in test)


def test_ingredient_tags_and_recipe_collection():
    tags = tag_ingredients(
        ["8 oz rice noodles", "1/4 cup chopped peanuts", "1 lb shrimp", "3 tbsp soy sauce",
         "1 cup coconut milk"]
    )  # fmt: skip
    assert tags == ["gluten", "non-vegetarian", "peanut", "shellfish"]
    assert tag_ingredients(["2 cups rice flour", "1 tbsp tamari", "1 cup oat milk"]) == []
    # alternatives tag only what all of them share
    assert (
        tag_ingredients(["2 cups chicken or vegetable broth", "1 tbsp butter or olive oil"]) == []
    )
    assert tag_ingredients(["1 lb chicken or pork"]) == ["meat", "non-vegetarian"]
    assert tag_ingredients(["Dough: 72-hour pizza dough"]) == ["gluten"]
    assert tag_ingredients(["8 rice paper wrappers", "4 oz rice noodle"]) == []
    assert not is_single_recipe("Ten Pho Recipes") and is_single_recipe("Pad Thai")
    assert clean_name("Easy Pad Thai (30 Minutes) Recipe") == "Easy Pad Thai"

    def post(path: str, body: dict) -> dict:
        if path == "/search":
            return {"data": [{"url": "https://www.reddit.com/x"}, {"url": "https://ex.com/a"}]}
        return {
            "data": {"json": {"name": "Lentil Soup", "ingredients": ["lentils", "onion", "stock"]}}
        }

    audit: list = []
    items = collect_recipes(post, ["lentil soup"], per_dish=3, log=lambda _: None, audit=audit)
    assert [(i.name, i.source_url) for i in items] == [("Lentil Soup", "https://ex.com/a")]
    assert audit[0]["ingredients"] == ["lentils", "onion", "stock"]


def test_answer_pools_are_disjoint_by_split():
    from memory_agent.data.augment import CARS, CITIES, EMPLOYERS, FIRST_NAMES, split_pool

    for bank in (CITIES, CARS, EMPLOYERS, FIRST_NAMES):
        pools = {s: set(split_pool(bank, s)) for s in ("train", "dev", "test", "benchmark")}
        assert all(len(pool) >= 2 for pool in pools.values())  # old_value samples two
        assert set().union(*pools.values()) == set(bank)
        for a, b in itertools.combinations(pools, 2):
            assert not pools[a] & pools[b]
