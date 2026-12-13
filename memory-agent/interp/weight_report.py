"""The L11.1 weight-diff map: every checkpoint's LoRA delta scanned and compared, written as tables.

Writes `norms.csv` (one row per checkpoint x layer x module), `pairs.csv` (one row per compared pair
x layer x module) and `summary.json` (ranked layers, totals) under the output folder.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

from interp.checkpoints import CHECKPOINTS, SFT_V2, Deltas, get_checkpoint, load_adapter
from interp.weight_diff import (
    BaseWeights,
    cosine,
    difference_norm,
    effective_rank,
    frobenius_norm,
    merge_deltas,
    negate,
    norm_table,
    subspace_overlap,
)

OVERLAP_K = 8


def _pair_rows(label: str, x: Deltas, y: Deltas, overlap: bool) -> list[dict]:
    rows = []
    for key in sorted(set(x) & set(y)):
        dx, dy = x[key], y[key]
        row = {
            "pair": label,
            "layer": key[0],
            "module": key[1],
            "norm_x": frobenius_norm(dx),
            "norm_y": frobenius_norm(dy),
            "cosine": cosine(dx, dy),
            "diff_norm": difference_norm(dx, dy),
        }
        if overlap:
            row["overlap_out"] = subspace_overlap(dx, dy, OVERLAP_K, "out")
            row["overlap_in"] = subspace_overlap(dx, dy, OVERLAP_K, "in")
            row["random_out"] = OVERLAP_K / dx.b.shape[0]
            row["random_in"] = OVERLAP_K / dx.a.shape[1]
        rows.append(row)
    return rows


def _increment(later: Deltas, earlier: Deltas) -> Deltas:
    return {k: merge_deltas(later[k], negate(earlier[k])) for k in later}


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def build_weight_report(adapters_root: Path, base_snapshot: Path, out: Path) -> dict:
    """Scan every registered checkpoint's last adapter; returns the summary it writes."""
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    base = BaseWeights(base_snapshot)
    sft_v2 = load_adapter(adapters_root, SFT_V2)
    own: dict[str, Deltas] = {}
    norm_rows = []
    for ckpt in CHECKPOINTS:
        if not ckpt.adapters:
            continue
        deltas = load_adapter(adapters_root, ckpt.adapters[-1])
        own[ckpt.name] = deltas
        under = sft_v2 if ckpt.stage == "grpo" else None
        norm_rows += [asdict(r) for r in norm_table(ckpt.name, deltas, base, under)]
        for row in norm_rows[-len(deltas) :]:
            row["effective_rank"] = effective_rank(deltas[(row["layer"], row["module"])])

    grpo = {n: d for n, d in own.items() if get_checkpoint(n).stage == "grpo"}
    best = own["grpo-b-300"]
    pairs = []
    pairs += _pair_rows("sft-v1 vs sft-v2", own["sft-v1"], own["sft-v2"], overlap=True)
    pairs += _pair_rows("sft-v2 vs grpo-b-300", own["sft-v2"], best, overlap=True)
    pairs += _pair_rows("grpo-a-200 vs grpo-b-200", own["grpo-a-200"], own["grpo-b-200"], False)
    fork = own["grpo-main-150"]
    pairs += _pair_rows(
        "a vs b increments 150->200",
        _increment(own["grpo-a-200"], fork),
        _increment(own["grpo-b-200"], fork),
        overlap=False,
    )
    for name, deltas in grpo.items():
        if name != "grpo-b-300":
            pairs += _pair_rows(f"{name} vs grpo-b-300", deltas, best, overlap=False)
    _write_csv(out / "norms.csv", norm_rows)
    _write_csv(out / "pairs.csv", pairs)
    summary = _summarize(norm_rows, pairs)
    summary["runtime_s"] = round(time.monotonic() - start, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _summarize(norm_rows: list[dict], pairs: list[dict]) -> dict:
    def total(name: str) -> float:
        return sum(r["norm"] ** 2 for r in norm_rows if r["checkpoint"] == name) ** 0.5

    def ranked(name: str, n: int = 10) -> list[dict]:
        rows = sorted(
            (r for r in norm_rows if r["checkpoint"] == name), key=lambda r: -r["relative"]
        )
        return [
            {k: r[k] for k in ("layer", "module", "norm", "relative", "effective_rank")}
            for r in rows[:n]
        ]

    def pair_mean(label: str, field: str, module: str | None = None) -> float:
        vals = [p[field] for p in pairs if p["pair"] == label and module in (None, p["module"])]
        return sum(vals) / len(vals)

    names = sorted({r["checkpoint"] for r in norm_rows}, key=lambda n: get_checkpoint(n).step)
    return {
        "total_norm": {n: total(n) for n in names},
        "top_moved_rl": ranked("grpo-b-300"),
        "top_moved_sft_v2": ranked("sft-v2"),
        "sft_v2_vs_rl": {
            m: {
                f: pair_mean("sft-v2 vs grpo-b-300", f, m)
                for f in ("cosine", "overlap_out", "overlap_in", "random_out", "random_in")
            }
            for m in ("q_proj", "v_proj")
        },
        "sft_v1_vs_v2_cosine": pair_mean("sft-v1 vs sft-v2", "cosine"),
        "a_vs_b_200_cosine": pair_mean("grpo-a-200 vs grpo-b-200", "cosine"),
        "a_vs_b_increment_cosine": pair_mean("a vs b increments 150->200", "cosine"),
    }
