"""Fresh test items (`memory_agent.data.fresh`) on the synthetic ConvoMem source of test_data."""

from collections import Counter

from guardrails.contamination import build_index, check_split
from memory_agent.data.convomem import ConvoMemReader
from memory_agent.data.fresh import fresh_episodes, fresh_plans
from memory_agent.data.overlay import join
from memory_agent.data.select import plan_split, split_personas
from tests.test_data import ITEMS, FakeSource

READER = ConvoMemReader(FakeSource())


def test_fresh_items_come_only_from_held_out_personas_and_pass_contamination():
    episodes = fresh_episodes(READER, 12, seed=7, items=ITEMS)
    groups = split_personas(READER, 7)
    allowed = {p.removesuffix(".json") for s in ("test", "benchmark") for p in groups[s]}
    assert len(episodes) == 12
    assert {e.source.persona for e in episodes} <= allowed
    assert {e.split for e in episodes} == {"test"}
    assert max(Counter(e.convomem_category for e in episodes).values()) <= 2  # balanced
    nuances = {p.nuance for e in episodes for p in e.probes}
    assert any(n.startswith("P1") for n in nuances)  # proactive runs when items are given
    train = join(READER, plan_split(READER, "train", 12, seed=0), [])
    row = check_split("fresh", episodes, build_index(train, 0.8, 25, 1), 25, 1)
    assert row["shared_personas"] == 0 and row["shared_convomem_ids"] == 0


def test_a_new_seed_gives_new_items_and_exclude_drops_published_ones():
    first = fresh_plans(READER, 12, seed=7)
    again = fresh_plans(READER, 12, seed=8)
    assert {p.id for p in first}.isdisjoint({p.id for p in again})
    published = frozenset(p.item for p in first)
    redo = fresh_plans(READER, 12, seed=7, exclude=published)
    assert published.isdisjoint({p.item for p in redo})


def test_without_items_the_proactive_nuance_is_skipped():
    episodes = fresh_episodes(READER, 6, seed=3)
    assert not any(p.nuance.startswith("P1") for e in episodes for p in e.probes)
