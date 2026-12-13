"""Command line for the checkpoint analyses; each subcommand writes under `--out` (reports/interp).

    python -m interp weights  # L11.1 weight-diff map (CPU, under a minute)
    python -m interp leaks    # L11.3 part 1: why forget probes leak, from saved evals (seconds)
    python -m interp lens     # L11.2 decision logit lens over checkpoints (torch MPS)
    python -m interp patch    # L11.3 part 2: which layers of RL's delta restore the forget call
    python -m interp attribute  # L11.4: which context spans drive forget, search and answers

`--adapters` (env MEMORY_AGENT_ADAPTERS) is a local copy of the halo-runs adapters laid out as the
bucket is (`<run>/checkpoint-<n>/adapter_*`); `--evals` (env MEMORY_AGENT_EVALS) holds the
`eval-<checkpoint>-test/seed*/` folders; `--episodes` (env MEMORY_AGENT_TEST_EPISODES) is the
test split those evals ran; `--items` (env MEMORY_AGENT_DECISION_ITEMS) is L10's decision-item
JSONL (`python -m memory_agent.weightedit items`).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from pathlib import Path

from interp import figures
from interp.attribution import load_decisions
from interp.checkpoints import CHECKPOINTS, resolve_base_snapshot
from interp.leaks import classify_all, summarize
from interp.lens import load_lens_items
from interp.lens_report import (
    forget_share_by_layer,
    run_attribution,
    run_lens,
    run_patching,
    summarize_answers,
    summarize_lens,
    summarize_spans,
)
from interp.models import configure_mps_memory
from interp.scores import read_all_scores
from interp.weight_report import build_weight_report

LENS_CHECKPOINTS = (
    "base",
    "sft-v2",
    "grpo-main-25",
    "grpo-main-50",
    "grpo-main-100",
    "grpo-main-150",
    "grpo-a-200",
    "grpo-b-200",
    "grpo-b-300",
)
LENS_PLOTTED = ("base", "sft-v2", "grpo-main-50", "grpo-main-150", "grpo-b-300")


def _path_arg(parser: argparse.ArgumentParser, flag: str, env: str, help_text: str) -> None:
    default = os.environ.get(env)
    parser.add_argument(
        flag,
        type=Path,
        default=Path(default) if default else None,
        required=default is None,
        help=f"{help_text} (env {env})",
    )


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def _cmd_weights(args: argparse.Namespace) -> None:
    out = args.out / "weights"
    summary = build_weight_report(args.adapters, resolve_base_snapshot(args.offline), out)
    norms = figures.read_csv(out / "norms.csv")
    pairs = figures.read_csv(out / "pairs.csv")
    figures.plot_weight_heatmaps(norms, out / "heatmap_relative_norms.png")
    figures.plot_rl_trajectory(norms, read_all_scores(args.evals), out / "rl_trajectory.png")
    figures.plot_rl_sft_overlap(pairs, out / "rl_sft_overlap.png")
    print(json.dumps(summary, indent=1))


def _cmd_leaks(args: argparse.Namespace) -> None:
    out = args.out / "leaks"
    out.mkdir(parents=True, exist_ok=True)
    rows = summarize(classify_all(args.evals, args.episodes))
    _write_rows(out / "leak_causes.csv", rows)
    order = [c.name for c in CHECKPOINTS]
    figures.plot_leak_causes(rows, order, out / "leak_causes.png")
    print(json.dumps(rows, indent=1))


def _cmd_lens(args: argparse.Namespace) -> None:
    out = args.out / "lens"
    items = load_lens_items(args.items, args.per_kind)
    snapshot = resolve_base_snapshot(args.offline)
    timings = run_lens(list(args.checkpoints), items, args.adapters, snapshot, out)
    done = [n for n in args.checkpoints if (out / f"{n}.jsonl").exists()]
    rows = summarize_lens(out, done)
    _write_rows(out / "lens_summary.csv", rows)
    if timings:
        (out / f"timings-{'-'.join(timings)}.json").write_text(json.dumps(timings, indent=1))
    plotted = [n for n in LENS_PLOTTED if n in done]
    kinds = sorted({r["kind"] for r in rows})
    curves = {k: {n: forget_share_by_layer(out, n, k) for n in plotted} for k in kinds}
    figures.plot_lens_forget(curves, out / "lens_forget_by_layer.png")
    print(json.dumps(rows, indent=1))


def _cmd_patch(args: argparse.Namespace) -> None:
    out = args.out / "patching"
    out.mkdir(parents=True, exist_ok=True)
    items = [i for i in load_lens_items(args.items, args.per_kind) if i.kind == "session_forget"]
    rows = run_patching(
        args.into, args.donor, items, args.adapters, resolve_base_snapshot(args.offline), args.width
    )
    stem = f"{args.donor}-into-{args.into}"
    (out / f"{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    figures.plot_patching(
        rows,
        f"{args.donor}'s RL delta patched into {args.into} (N={len(items)} forget requests)",
        out / f"{stem}.png",
    )


def _cmd_attribute(args: argparse.Namespace) -> None:
    out = args.out / "attribution"
    plan = {("forget", "session"): args.forget}
    for category in ("recall", "update"):
        plan[("act", category)] = args.act
        plan[("answer", category)] = args.answer
    decisions = load_decisions(args.items, plan)
    if args.limit:
        decisions = decisions[: args.limit]
    snapshot = resolve_base_snapshot(args.offline)
    run_attribution(list(args.checkpoints), decisions, args.adapters, snapshot, out)
    done = [n for n in args.checkpoints if (out / f"{n}.jsonl").exists()]
    rows = [
        json.loads(line) for n in done for line in (out / f"{n}.jsonl").read_text().splitlines()
    ]
    answers = summarize_answers(rows)
    spans = summarize_spans(rows)
    _write_rows(out / "answer_outcomes.csv", answers)
    _write_rows(out / "span_attribution.csv", spans)
    figures.plot_answer_outcomes(answers, out / "answer_outcomes.png")
    figures.plot_span_attribution(spans, done, out / "span_attribution.png")
    print(json.dumps(answers, indent=1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m interp", description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("reports/interp"))
    parser.add_argument("--offline", action="store_true", help="use only the local HF cache")
    parser.add_argument(
        "--mps-memory-gb",
        type=float,
        default=16.0,
        help="cap on this process's Apple-GPU memory; the Mac is shared with other model jobs",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    weights = sub.add_parser("weights", help="L11.1 weight-diff map across checkpoints")
    _path_arg(weights, "--adapters", "MEMORY_AGENT_ADAPTERS", "local halo-runs adapter root")
    _path_arg(weights, "--evals", "MEMORY_AGENT_EVALS", "folder of eval-*-test runs")
    weights.set_defaults(func=_cmd_weights)

    leaks = sub.add_parser("leaks", help="L11.3: cause of every forget-probe leak per checkpoint")
    _path_arg(leaks, "--evals", "MEMORY_AGENT_EVALS", "folder of eval-*-test runs")
    _path_arg(leaks, "--episodes", "MEMORY_AGENT_TEST_EPISODES", "test-split episodes JSONL")
    leaks.set_defaults(func=_cmd_leaks)

    for name, func, help_text in (
        ("lens", _cmd_lens, "L11.2 decision logit lens per checkpoint"),
        ("patch", _cmd_patch, "L11.3 weight patching of RL's delta by layer band"),
        ("attribute", _cmd_attribute, "L11.4 gradient x input attribution of memory decisions"),
    ):
        p = sub.add_parser(name, help=help_text)
        _path_arg(p, "--adapters", "MEMORY_AGENT_ADAPTERS", "local halo-runs adapter root")
        _path_arg(p, "--items", "MEMORY_AGENT_DECISION_ITEMS", "L10 decision items JSONL")
        p.set_defaults(func=func)
        if name == "attribute":
            p.add_argument("--checkpoints", nargs="+", default=("base", "sft-v2", "grpo-b-300"))
            p.add_argument("--forget", type=int, default=40, help="forget-request decisions")
            p.add_argument(
                "--act",
                type=int,
                default=30,
                help="search-or-answer decisions per category (recall, update)",
            )
            p.add_argument(
                "--answer",
                type=int,
                default=40,
                help="final answers after a search, per category (recall, update)",
            )
            p.add_argument("--limit", type=int, default=0, help="first N decisions only (timing)")
            continue
        p.add_argument("--per-kind", type=int, default=100, help="items sampled per kind")
        if name == "lens":
            p.add_argument("--checkpoints", nargs="+", default=LENS_CHECKPOINTS)
        else:
            p.add_argument("--into", default="sft-v2", help="checkpoint that receives the patch")
            p.add_argument("--donor", default="grpo-main-150", help="checkpoint whose delta moves")
            p.add_argument("--width", type=int, default=4, help="layers per patched band")
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = build_parser().parse_args(argv)
    configure_mps_memory(args.mps_memory_gb)
    args.func(args)


if __name__ == "__main__":
    main()
