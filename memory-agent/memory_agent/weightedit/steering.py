"""Contrastive steering vectors read at decision points (L10.3).

A vector is, per layer, the mean residual at the decision token on one side minus the other:
either two models on the same prefixes (GRPO minus SFT: the RL change as a direction), or one
model on two kinds of prefix (forget sessions minus plain sessions: the forget decision). The
scorer adds `alpha * v / |v|` at one layer, on decision tokens only (ASA-style gating).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from memory_agent.weightedit.edits import REFERENCE_SPECS
from memory_agent.weightedit.items import DecisionItem, load_items
from memory_agent.weightedit.mlx_backend import MLXScorer


def _sample(items: list[DecisionItem], kind: str, limit: int, seed: int = 0) -> list[DecisionItem]:
    chosen = [i for i in items if i.kind == kind]
    if not chosen:
        raise ValueError(f"no items of kind {kind!r}")
    random.Random(seed).shuffle(chosen)
    return chosen[:limit]


def extract_vector(args: argparse.Namespace) -> None:
    if bool(args.neg_spec) == bool(args.neg_kind):
        raise SystemExit(
            "give exactly one of --neg-spec (model diff) or --neg-kind (kind contrast)"
        )
    items = load_items(args.items)
    pos_items = _sample(items, args.kind, args.limit)
    scorer = MLXScorer()
    scorer.apply_spec(REFERENCE_SPECS[args.pos_spec])
    pos = scorer.activations(pos_items)
    if args.neg_spec:
        scorer.apply_spec(REFERENCE_SPECS[args.neg_spec])
        neg = scorer.activations(pos_items)
    else:
        neg = scorer.activations(_sample(items, args.neg_kind, args.limit))
    vector = pos.mean(axis=0) - neg.mean(axis=0)  # [n_layers, hidden]
    np.save(args.out, vector.astype(np.float32))
    norms = np.linalg.norm(vector, axis=-1)
    resid = np.linalg.norm(pos.mean(axis=0), axis=-1)
    meta = {
        "kind": args.kind,
        "pos_spec": args.pos_spec,
        "neg_spec": args.neg_spec,
        "neg_kind": args.neg_kind,
        "n": len(pos_items),
        "norm_by_layer": norms.round(3).tolist(),
        "relative_norm_by_layer": (norms / resid).round(4).tolist(),
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("kind", "pos_spec", "neg_spec", "neg_kind", "n")}))
