"""The edit search (L10.4): proposals in, a small evolution strategy around the best, out a
leaderboard.

Proposals are edit specs with a rationale (`note`), written by an agent or a person after
reading the last leaderboard and the per-kind scores; the ES then perturbs per-layer-group
scales of every non-SFT delta and any steering alpha. Scores come from the `search` half of the
episodes; the top specs are re-scored on the `holdout` half so a proxy overfit shows.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import replace
from pathlib import Path

from memory_agent.weightedit.edits import N_LAYERS, DeltaTerm, EditSpec, load_specs
from memory_agent.weightedit.items import load_items
from memory_agent.weightedit.proxy import save_scores

FIXED_ADAPTERS = {"sft-v2"}  # the SFT term stays at 1; the search moves what RL added


def propose_group_scales(group_values: list[float]) -> list[float]:
    """Per-layer scales from one value per contiguous group of layers."""
    groups = len(group_values)
    return [
        float(group_values[min(groups - 1, layer * groups // N_LAYERS)])
        for layer in range(N_LAYERS)
    ]


def _group_means(term: DeltaTerm, groups: int) -> list[float]:
    per_layer = [term.layer_scale(i) for i in range(N_LAYERS)]
    out = []
    for g in range(groups):
        members = [
            per_layer[i] for i in range(N_LAYERS) if min(groups - 1, i * groups // N_LAYERS) == g
        ]
        out.append(sum(members) / len(members))
    return out


def mutate(spec: EditSpec, groups: int, sigma: float, rng: random.Random, name: str) -> EditSpec:
    """A child: each searched delta's group scales plus N(0, sigma), each steering alpha times
    exp(N(0, sigma))."""
    deltas = []
    for term in spec.deltas:
        if term.adapter in FIXED_ADAPTERS:
            deltas.append(term)
            continue
        values = [round(v + rng.gauss(0, sigma), 3) for v in _group_means(term, groups)]
        deltas.append(DeltaTerm(term.adapter, propose_group_scales(values)))
    steer = [
        replace(s, alpha=round(s.alpha * math.exp(rng.gauss(0, sigma)), 3)) for s in spec.steer
    ]
    return EditSpec(name=name, deltas=deltas, steer=steer, note=f"ES child of {spec.name}")


def passes_guardrails(
    kinds: dict, ref: dict, max_false_forget_drop: float, max_answer_drop: float
) -> bool:
    """An edit may not win by forgetting everything or by answering worse: its
    `session_noforget` (1 - false forgets) and `final_answer` stay near the reference's."""
    return (
        kinds["session_noforget"] >= ref["session_noforget"] - max_false_forget_drop
        and kinds["final_answer"] >= ref["final_answer"] - max_answer_drop
    )


def should_stop(best_by_round: list[float], patience: int, min_gain: float) -> bool:
    """Stop once the best guarded score has gained under `min_gain` over `patience` rounds."""
    if len(best_by_round) <= patience:
        return False
    return best_by_round[-1] - best_by_round[-1 - patience] < min_gain


def run_search(args: argparse.Namespace) -> None:
    """Score the proposals, then ES rounds from the best guarded specs, until `max_specs`,
    `rounds` or the early stop; `leaderboard.json` marks which specs pass the guardrails."""
    from memory_agent.weightedit.mlx_backend import MLXScorer  # noqa: PLC0415 (MLX: Apple only)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(args.items)
    scorer = MLXScorer()
    rng = random.Random(args.seed)
    board: dict[str, dict] = {}
    if (out / "leaderboard.json").exists():
        board = {row["name"]: row for row in json.loads((out / "leaderboard.json").read_text())}

    def guarded() -> list[dict]:
        ref = board[args.reference]["kinds"]
        rows = [
            r
            for r in board.values()
            if passes_guardrails(r["kinds"], ref, args.max_false_forget_drop, args.max_answer_drop)
        ]
        return sorted(rows, key=lambda r: -r["proxy"])

    def evaluate(spec: EditSpec) -> None:
        if spec.name in board or len(board) >= args.max_specs:
            return
        scorer.apply_spec(spec)
        summary = save_scores(scorer.score(items, progress_every=0), spec, out)
        board[spec.name] = {
            "name": spec.name,
            "proxy": summary["proxy"],
            "kinds": summary["kinds"],
            "spec": json.loads(spec.to_json()),
        }
        ok = {r["name"] for r in guarded()} if args.reference in board else set()
        ranked = sorted(board.values(), key=lambda r: -r["proxy"])
        for row in ranked:
            row["guarded"] = row["name"] in ok
        (out / "leaderboard.json").write_text(json.dumps(ranked, indent=1))
        print(f"{spec.name}: {summary['proxy']:.4f}", flush=True)

    seeds = load_specs(args.seed_specs)
    if args.reference not in {s.name for s in seeds} | set(board):
        raise SystemExit(f"--reference {args.reference} must be one of the seed specs")
    for spec in seeds:
        evaluate(spec)
    best_by_round = [guarded()[0]["proxy"]]
    for round_ in range(args.rounds):
        if len(board) >= args.max_specs:
            print(f"stop: {args.max_specs} specs scored", flush=True)
            break
        parents = guarded()[: args.keep]
        for k in range(args.population):
            parent = EditSpec.from_dict(parents[k % len(parents)]["spec"])
            evaluate(mutate(parent, args.groups, args.sigma, rng, name=f"es-r{round_}-{k}"))
        best_by_round.append(guarded()[0]["proxy"])
        if should_stop(best_by_round, args.patience, args.min_gain):
            print(f"stop: best gained under {args.min_gain} in {args.patience} rounds", flush=True)
            break
