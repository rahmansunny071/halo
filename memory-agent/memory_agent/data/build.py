"""Data lane CLI. Writes outside the repo only: data goes to a private HF dataset, never into git.

    python -m memory_agent.data.build plan --out DIR [--seed 0 --train 2000 --test 300]
    python -m memory_agent.data.build augment --out DIR [--items items.jsonl --smooth-model ID]
    python -m memory_agent.data.build join --out DIR
    python -m memory_agent.data.build check --out DIR
    python -m memory_agent.data.build items --out DIR [--per-dish 6]

`plan` writes `plans_<split>.jsonl` (ConvoMem ids only) for train, dev, test and benchmark, and
prints category counts. `augment` writes the convomem-memops overlay `overlay_<split>.jsonl`
(train, dev and test; the benchmark slice stays untouched). `join` writes full
`episodes_<split>.jsonl`. `check` asserts no persona is shared between splits and reports exact
and near duplicates. `items` scrapes real recipes with Firecrawl
(budget-guarded) into `items.jsonl`, for `augment --items`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

import budget
from memory_agent.data.augment import GENERATORS, Augmentation, Context, augment
from memory_agent.data.convomem import ConvoMemReader
from memory_agent.data.dedup import cross_split_duplicates, drop_near_duplicates, persona_overlap
from memory_agent.data.items import DISHES, collect_recipes, firecrawl_post
from memory_agent.data.overlay import (
    OpenAISmoother,
    join,
    read_items,
    read_overlay,
    read_plans,
    write_jsonl,
)
from memory_agent.data.select import SPLITS, EpisodePlan, category_counts, plan_split
from memory_agent.schema import dump_episodes, load_episodes

AUGMENTED_SPLITS = ("train", "dev", "test")
SPLIT_SEED_OFFSET = {"train": 0, "dev": 2000, "test": 1000}  # separate seeds per split


def refuse_repo_path(out: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    if out.resolve().is_relative_to(repo):
        raise SystemExit(f"--out {out} is inside the repo; data must stay outside git")


def cmd_plan(args: argparse.Namespace, reader: ConvoMemReader) -> None:
    sizes = {"train": args.train, "dev": args.dev, "test": args.test, "benchmark": args.benchmark}
    for split, n in sizes.items():
        plans = plan_split(reader, split, n, args.seed)
        write_jsonl(plans, args.out / f"plans_{split}.jsonl")
        counts = dict(sorted(category_counts(plans).items()))
        print(
            f"{split}: {len(plans)} episodes, {len({p.persona for p in plans})} personas, {counts}"
        )


def cmd_augment(args: argparse.Namespace, reader: ConvoMemReader) -> None:
    items = read_items(args.items) if args.items else []
    smoother = None
    if args.smooth_model:
        client = OpenAI(
            base_url=args.smooth_base_url, api_key=os.environ[args.smooth_key_env], max_retries=6
        )
        provider = budget.provider_for_url(args.smooth_base_url)
        meter = provider and budget.SpendMeter(
            provider, args.smooth_price_in, args.smooth_price_out, purpose="data"
        )
        smoother = OpenAISmoother(args.smooth_model, client, meter=meter or None)
    generators = [g for g in GENERATORS if g != "proactive" or items]
    for split in args.splits:
        seed = args.seed + SPLIT_SEED_OFFSET[split]
        plans = read_plans(args.out / f"plans_{split}.jsonl")

        def one(
            indexed: tuple[int, EpisodePlan], seed: int = seed, split: str = split
        ) -> list[Augmentation]:
            index, plan = indexed
            reword = smoother if args.smooth_limit is None or index < args.smooth_limit else None
            ctx = Context(
                episode_id=plan.id,
                convomem_item=plan.item,
                session_dates=[s.date for s in plan.sessions],
                probe_date=plan.probe_date,
                items=items,
                split=split,
            )
            return augment(ctx, seed, generators, reword, args.per_episode)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = [row for rows in pool.map(one, enumerate(plans)) for row in rows]
        write_jsonl(rows, args.out / f"overlay_{split}.jsonl")
        reworded = sum(bool(r.generated_with) for r in rows)
        print(f"{split}: {len(rows)} overlay rows, {reworded} reworded")
    if isinstance(smoother, OpenAISmoother):
        print(f"smoothing: {smoother.calls} calls, {smoother.failures} failed")


def cmd_join(args: argparse.Namespace, reader: ConvoMemReader) -> None:
    for split in SPLITS:
        overlay_path = args.out / f"overlay_{split}.jsonl"
        overlay = read_overlay(overlay_path) if overlay_path.exists() else []
        episodes = join(reader, read_plans(args.out / f"plans_{split}.jsonl"), overlay)
        kept = drop_near_duplicates(episodes)
        dump_episodes(kept, args.out / f"episodes_{split}.jsonl")
        print(
            f"{split}: {len(kept)} episodes ({len(episodes) - len(kept)} near duplicates dropped)"
        )


def cmd_check(args: argparse.Namespace, reader: ConvoMemReader) -> None:
    splits = {s: load_episodes(args.out / f"episodes_{s}.jsonl") for s in SPLITS}
    for a, b in itertools.combinations(SPLITS, 2):
        shared = persona_overlap(splits[a], splits[b])
        if shared:
            raise SystemExit(f"personas shared by {a} and {b}: {len(shared)}")
        dups = cross_split_duplicates(splits[a], splits[b])
        print(f"{a}/{b}: no shared personas; {len(dups)} exact or near duplicates")


def cmd_items(args: argparse.Namespace, reader: ConvoMemReader) -> None:
    env = budget.load_env()
    estimate = len(DISHES) * (2 + 5 * args.per_dish)  # 2 credits a search, 5 a JSON scrape
    if not budget.guard("firecrawl", estimate, env, "data"):
        raise SystemExit("Firecrawl budget guard refused the item scrape")
    audit: list[dict] = []
    items = collect_recipes(
        firecrawl_post(env["FIRECRAWL_API_KEY"]),
        DISHES,
        args.per_dish,
        audit=audit,
        workers=2,
        cache=args.out / "items_cache",
    )
    write_jsonl(items, args.out / "items.jsonl")
    with open(args.out / "items_audit.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in audit)
    print(
        f"{len(items)} recipes; attributes: {dict(Counter(a for i in items for a in i.attributes))}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["plan", "augment", "join", "check", "items"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--dev", type=int, default=120)
    parser.add_argument("--test", type=int, default=300)
    parser.add_argument("--benchmark", type=int, default=300)
    parser.add_argument("--items", type=Path, default=None, help="real items JSONL (Firecrawl)")
    parser.add_argument("--per-dish", type=int, default=6, help="recipes scraped per dish")
    parser.add_argument("--per-episode", type=int, default=3, help="nuances per episode")
    parser.add_argument("--smooth-model", default=None, help="open-weight model id for wording")
    parser.add_argument("--smooth-base-url", default="https://api.studio.nebius.com/v1/")
    parser.add_argument("--smooth-key-env", default="NEBIUS_API_KEY")
    parser.add_argument(
        "--smooth-price-in", type=float, default=0.15, help="$ per 1M prompt tokens (gpt-oss-120b)"
    )
    parser.add_argument(
        "--smooth-price-out", type=float, default=0.60, help="$ per 1M output tokens"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=AUGMENTED_SPLITS,
        default=list(AUGMENTED_SPLITS),
        help="splits to augment (overlay files of the others are left as they are)",
    )
    parser.add_argument("--workers", type=int, default=1, help="episodes augmented in parallel")
    parser.add_argument(
        "--smooth-limit", type=int, default=None, help="reword only the first N episodes per split"
    )
    args = parser.parse_args(argv)
    refuse_repo_path(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    commands = {
        "plan": cmd_plan,
        "augment": cmd_augment,
        "join": cmd_join,
        "check": cmd_check,
        "items": cmd_items,
    }
    commands[args.command](args, ConvoMemReader())


if __name__ == "__main__":
    main()
