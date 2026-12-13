"""Offline lookup benchmark: `python memory-agent/lookup_bench.py build|run ...`.

`build` turns saved eval runs into benchmark cases (see `memory_agent/lookup_bench.py`), one file
per set in `lookup_bench_sets.json`. `run` scores lookup variants on those cases and prints a
table per set and source; `--json` writes everything. No model is called; rates only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memory_agent import lookup
from memory_agent.lookup_bench import Bench, build_bench, headline, score
from memory_agent.schema import load_episodes

HERE = Path(__file__).parent
SPEC = HERE / "lookup_bench_sets.json"


def _runs(results: Path, sources: dict[str, list[str]]):
    for source, paths in sources.items():
        for rel in paths:
            with open(results / rel, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield source, json.loads(line)


def build(args) -> None:
    spec = json.loads(SPEC.read_text())
    episodes = {e.id: e for name in spec["episodes"] for e in load_episodes(args.data / name)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, sources in spec["sets"].items():
        bench = build_bench(_runs(args.results, sources), episodes)
        bench.save(args.out / f"{name}.json")
        print(f"{name}: {len(bench.cases)} cases, {len(bench.stores)} stores")


def _subset(bench: Bench, source: str | None) -> Bench:
    if source is None:
        return bench
    return Bench(bench.stores, [c for c in bench.cases if c.source == source])


def run(args) -> dict:
    variants = [lookup.get(v) for v in args.variants]
    if any(v.embed for v in variants):
        from memory_agent.lookup_embed import build_embedder  # noqa: PLC0415 (optional extra)

        lookup.set_embedder(build_embedder(args.embed_model))
    out: dict = {}
    for name in args.sets:
        bench = Bench.load(args.out / f"{name}.json")
        sources = [None, *sorted({c.source for c in bench.cases})] if args.by_source else [None]
        for source in sources:
            part = _subset(bench, source)
            label = f"{name}/{source or 'all'}"
            for view in args.views:
                print(f"\n{label} · queries: {view}")
                header = ("found", "upd", "wrong1st", "falsehit", "tok")
                print(f"  {'variant':<24}" + "".join(f"{h:>9}" for h in header))
                for cfg in variants:
                    summary = score(part, cfg, view)
                    head = headline(summary)
                    out.setdefault(label, {}).setdefault(view, {})[cfg.name] = {
                        "headline": head,
                        "summary": summary,
                    }
                    cells = [
                        f"{100 * v:.1f}" if isinstance(v, float) and k != "tokens" else str(v)
                        for k, v in head.items()
                    ]
                    print(f"  {cfg.name:<24}" + "".join(f"{c:>9}" for c in cells))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="folder for the case files")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the case files from saved runs")
    b.add_argument("--results", type=Path, required=True, help="root of the saved eval runs")
    b.add_argument("--data", type=Path, required=True, help="folder of the episode files")
    r = sub.add_parser("run", help="score lookup variants")
    r.add_argument("--sets", nargs="+", default=["tune"])
    r.add_argument("--variants", nargs="+", default=list(lookup.VARIANTS))
    r.add_argument("--views", nargs="+", default=["model"], choices=["model", "question"])
    r.add_argument("--by-source", action="store_true")
    r.add_argument("--json", type=Path, default=None)
    r.add_argument(
        "--embed-model",
        default="minishlab/potion-base-8M",
        help="model2vec model for embed variants",
    )
    args = parser.parse_args(argv)
    build(args) if args.command == "build" else run(args)


if __name__ == "__main__":
    main()
