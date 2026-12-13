"""`python -m memory_agent.weightedit <command>`: build items, score edits, check the gate.

    items   --episodes E --traj base=P --traj sft-v2=P ... --n-episodes 40 --out items.jsonl
    specs   expo --lambdas 0,0.5,1,1.5,2 --grpo grpo-b-300 --out specs.json
    score   --items items.jsonl (--ref base --ref sft-v2 | --specs specs.json) --out-dir D
    gate    --scores D/base.scores.jsonl D/sft-v2.scores.jsonl D/grpo-b-300.scores.jsonl
    steer   --items items.jsonl --kind session_forget --pos-spec grpo-b-300 --neg-spec sft-v2
            --out v.npy
    search  --items items.jsonl --seed-specs specs.json --out-dir D
    export  --specs specs.json --name expo-grpo-b-300-1.5 --out DIR

MLX is imported only by the commands that run the model (score, steer, search, export).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from memory_agent.schema import load_episodes
from memory_agent.weightedit.edits import REFERENCE_SPECS, EditSpec, load_specs, scan_specs
from memory_agent.weightedit.items import (
    build_item_set,
    dump_items,
    load_items,
    load_trajectories,
)
from memory_agent.weightedit.proxy import gate, load_scores, save_scores

logger = logging.getLogger(__name__)


def _specs_from_args(args: argparse.Namespace) -> list[EditSpec]:
    specs = [REFERENCE_SPECS[name] for name in args.ref or []]
    if args.specs:
        specs += load_specs(args.specs)
    if not specs:
        raise SystemExit("give --ref <name> or --specs <file>")
    return specs


def cmd_items(args: argparse.Namespace) -> None:
    sources = {}
    for pair in args.traj:
        name, _, path = pair.partition("=")
        sources[name] = load_trajectories(path)
    items = build_item_set(
        load_episodes(args.episodes), sources, args.n_episodes, split=args.split, seed=args.seed
    )
    dump_items(items, args.out)
    print(f"{len(items)} items from {len({i.episode_id for i in items})} episodes -> {args.out}")


def cmd_specs(args: argparse.Namespace) -> None:
    lambdas = [float(x) for x in args.lambdas.split(",")]
    specs = scan_specs(lambdas, grpo=args.grpo)
    Path(args.out).write_text(json.dumps([json.loads(s.to_json()) for s in specs], indent=1))
    print(f"{len(specs)} specs -> {args.out}")


def cmd_score(args: argparse.Namespace) -> None:
    from memory_agent.weightedit.mlx_backend import MLXScorer  # noqa: PLC0415 (MLX: Apple only)

    items = load_items(args.items)
    scorer = MLXScorer()
    for spec in _specs_from_args(args):
        out = Path(args.out_dir)
        if args.skip_done and (out / f"{spec.name}.summary.json").exists():
            continue
        scorer.apply_spec(spec)
        summary = save_scores(scorer.score(items), spec, out)
        print(
            f"{spec.name}: proxy {summary['proxy']:.4f} {json.dumps(summary['kinds'])}", flush=True
        )


def cmd_gate(args: argparse.Namespace) -> None:
    ordered = [(Path(p).name.removesuffix(".scores.jsonl"), load_scores(p)) for p in args.scores]
    result = gate(ordered, n=args.bootstrap)
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    sys.exit(0 if result["passed"] else 1)


def cmd_export(args: argparse.Namespace) -> None:
    from memory_agent.weightedit.mlx_backend import MLXScorer  # noqa: PLC0415 (MLX: Apple only)

    (spec,) = [s for s in _specs_from_args(args) if s.name == args.name]
    scorer = MLXScorer()
    scorer.apply_spec(spec)
    print(scorer.export(args.out))


def cmd_steer(args: argparse.Namespace) -> None:
    from memory_agent.weightedit.steering import extract_vector  # noqa: PLC0415 (MLX: Apple only)

    extract_vector(args)


def cmd_search(args: argparse.Namespace) -> None:
    from memory_agent.weightedit.search import run_search  # noqa: PLC0415 (MLX: Apple only)

    run_search(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m memory_agent.weightedit")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("items", help="build decision items from episodes and trajectories")
    p.add_argument("--episodes", required=True)
    p.add_argument("--traj", action="append", required=True, help="name=path/to/episodes.jsonl")
    p.add_argument("--n-episodes", type=int, default=40)
    p.add_argument("--split", choices=["all", "search", "holdout"], default="all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_items)

    p = sub.add_parser("specs", help="write a scan of edit specs")
    p.add_argument("kind", choices=["expo"])
    p.add_argument("--lambdas", default="0,0.5,1,1.25,1.5,2")
    p.add_argument("--grpo", default="grpo-b-300")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_specs)

    p = sub.add_parser("score", help="score edit specs on decision items (MLX)")
    p.add_argument("--items", required=True)
    p.add_argument("--ref", action="append", choices=sorted(REFERENCE_SPECS))
    p.add_argument("--specs")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--skip-done", action="store_true")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("gate", help="check the proxy ranks the given score files in order")
    p.add_argument("--scores", nargs="+", required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out")
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("export", help="save one edited model as HF safetensors for vLLM (MLX)")
    p.add_argument("--ref", action="append", choices=sorted(REFERENCE_SPECS))
    p.add_argument("--specs")
    p.add_argument("--name", required=True, help="the spec to export")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("steer", help="extract a contrastive steering vector (MLX)")
    p.add_argument("--items", required=True)
    p.add_argument("--kind", required=True, help="item kind whose prefixes are read")
    p.add_argument("--pos-spec", required=True, help="reference model of the positive side")
    p.add_argument("--neg-spec", help="reference model of the negative side (model-diff vector)")
    p.add_argument("--neg-kind", help="item kind of the negative side (same model, contrast kinds)")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_steer)

    p = sub.add_parser("search", help="proposal + evolution-strategy search over edit specs (MLX)")
    p.add_argument("--items", required=True)
    p.add_argument("--seed-specs", required=True, help="specs to start from (proposals)")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--population", type=int, default=6)
    p.add_argument("--sigma", type=float, default=0.25)
    p.add_argument("--groups", type=int, default=6, help="layer groups that share one scale")
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--max-specs", type=int, default=40, help="hard cap on specs scored")
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--min-gain", type=float, default=0.003, help="early stop below this gain")
    p.add_argument("--reference", default="p-ref-b300", help="seed spec the guardrails compare to")
    p.add_argument("--max-false-forget-drop", type=float, default=0.03)
    p.add_argument("--max-answer-drop", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(func=cmd_search)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = build_parser().parse_args(argv)
    args.func(args)
