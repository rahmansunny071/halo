"""Fresh test episodes of the test split's kinds, with no paid generator, checked against train.

    python -m memory_agent.data.fresh --n 100 --seed 7 --train TRAIN.jsonl --out DIR \\
        [--items items.jsonl] [--exclude episodes_test.jsonl]

Same pipeline as the published test split (`build.py` plan, augment, join): ConvoMem items of the
held-out personas (never a train or dev persona), mixed with the same persona's filler, plus the
same template nuances with the test split's own answer values. A new `--seed` picks new items,
histories, dates and values. Differences from the published split: the nuance turns keep their
template wording (the published split was reworded by gpt-oss-120b, a paid call; `--smooth-model`
in `build.py augment` does that), and without `--items` (the recipe table scraped with Firecrawl,
shipped with the dataset) the proactive-constraint nuance is skipped. Needs the `data` extra
(convomem-arena, public, MIT; ConvoMem is read from the HF Hub). Writes
`episodes_fresh.jsonl` and `contamination.json`; exits 1 when a contamination check fails.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

from convomem_arena.data import CATEGORIES

from guardrails.contamination import build_index, check_split
from memory_agent.data.augment import GENERATORS, augment
from memory_agent.data.augment import Context as AugmentContext
from memory_agent.data.build import SPLIT_SEED_OFFSET, refuse_repo_path
from memory_agent.data.convomem import ConvoMemReader, ItemRef
from memory_agent.data.dedup import drop_near_duplicates
from memory_agent.data.overlay import join, read_items
from memory_agent.data.select import EpisodePlan, plan_episode, select_items, split_personas
from memory_agent.schema import Episode, dump_episodes, load_episodes

HELD_OUT = ("test", "benchmark")  # every persona that is neither train nor dev
OVERSAMPLE = 3  # items drawn per wanted episode, so excluded and duplicate items leave enough


def fresh_plans(
    reader: ConvoMemReader, n: int, seed: int, exclude: frozenset[str] = frozenset()
) -> list[EpisodePlan]:
    """`n` plans balanced over the ConvoMem categories, from held-out personas only, skipping
    the ConvoMem items in `exclude`."""
    groups = split_personas(reader, seed)
    personas = [p for split in HELD_OUT for p in groups[split]]
    per_category = OVERSAMPLE * -(-n // len(CATEGORIES))
    by_category: dict[str, list[ItemRef]] = {c: [] for c in CATEGORIES}
    for ref in select_items(reader, personas, per_category, seed):
        if ref.id not in exclude:
            by_category[ref.category].append(ref)
    refs = [r for r in itertools.chain(*itertools.zip_longest(*by_category.values())) if r][:n]
    return [plan_episode(reader, ref, "test", seed) for ref in refs]


def fresh_episodes(
    reader: ConvoMemReader,
    n: int,
    seed: int,
    items: list | None = None,
    exclude: frozenset[str] = frozenset(),
    per_episode: int = 3,
) -> list[Episode]:
    """Plan, augment with the template nuances (no rewording), join, drop near duplicates."""
    plans = fresh_plans(reader, n, seed, exclude)
    generators = [g for g in GENERATORS if g != "proactive" or items]
    aug_seed = seed + SPLIT_SEED_OFFSET["test"]
    overlay = [
        aug
        for plan in plans
        for aug in augment(
            AugmentContext(
                episode_id=plan.id,
                convomem_item=plan.item,
                session_dates=[s.date for s in plan.sessions],
                probe_date=plan.probe_date,
                items=items or [],
                split="test",
            ),
            aug_seed,
            generators,
            None,
            per_episode,
        )
    ]
    return drop_near_duplicates(join(reader, plans, overlay))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=100, help="episodes to make")
    parser.add_argument(
        "--seed", type=int, required=True, help="a seed the published split did not use (it used 0)"
    )
    parser.add_argument(
        "--train", type=Path, required=True, help="train episodes JSONL to check against"
    )
    parser.add_argument("--out", type=Path, required=True, help="output folder, outside the repo")
    parser.add_argument(
        "--items", type=Path, default=None, help="recipe items JSONL (proactive nuance)"
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="episodes JSONL whose ConvoMem items are left out (e.g. the published test split)",
    )
    parser.add_argument("--per-episode", type=int, default=3, help="nuances per episode")
    args = parser.parse_args(argv)
    refuse_repo_path(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    exclude = frozenset(
        item
        for path in args.exclude
        for e in load_episodes(path)
        for item in e.source.convomem_items
    )
    items = read_items(args.items) if args.items else None
    episodes = fresh_episodes(ConvoMemReader(), args.n, args.seed, items, exclude, args.per_episode)
    dump_episodes(episodes, args.out / "episodes_fresh.jsonl")
    row = check_split("fresh", episodes, build_index(load_episodes(args.train), 0.8, 25, 1), 25, 1)
    (args.out / "contamination.json").write_text(json.dumps(row, indent=1))
    probes = sum(len(e.probes) for e in episodes)
    print(f"{len(episodes)} fresh episodes, {probes} probes -> {args.out / 'episodes_fresh.jsonl'}")
    hard = ("shared_personas", "shared_convomem_ids", "exact_turns", "exact_cm_questions",
            "near_sessions", "near_episodes")  # fmt: skip
    print("contamination vs train: " + ", ".join(f"{k} {row[k]}" for k in hard)
          + f"; 13-gram overlap max {100 * row['ngram_overlap_max']:.1f}%"
          + f" -> {'PASS' if row['passed'] else 'FAIL'}")  # fmt: skip
    return 0 if row["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
