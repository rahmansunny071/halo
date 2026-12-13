"""Where training moved the weights: norms, overlaps and alignment of LoRA deltas, no forward pass.

All quantities are computed in low-rank form (r x r Gram products), so a full checkpoint scan runs
on a laptop CPU in seconds; only the relative norm reads base weights.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

from interp.checkpoints import Deltas, LoraDelta


def frobenius_norm(delta: LoraDelta) -> float:
    gram = (delta.b.T @ delta.b) * (delta.a @ delta.a.T)
    return delta.scale * float(gram.sum().clamp_min(0).sqrt())


def inner_product(x: LoraDelta, y: LoraDelta) -> float:
    """Frobenius inner product <dense(x), dense(y)> without forming either matrix."""
    return x.scale * y.scale * float(((x.b.T @ y.b) * (x.a @ y.a.T)).sum())


def cosine(x: LoraDelta, y: LoraDelta) -> float:
    denom = frobenius_norm(x) * frobenius_norm(y)
    return inner_product(x, y) / denom if denom else 0.0


def difference_norm(x: LoraDelta, y: LoraDelta) -> float:
    sq = frobenius_norm(x) ** 2 + frobenius_norm(y) ** 2 - 2 * inner_product(x, y)
    return max(sq, 0.0) ** 0.5


def lowrank_svd(delta: LoraDelta) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact SVD of `scale * B @ A` via two thin QRs: returns U (out x r), S (r), V (in x r)."""
    qb, rb = torch.linalg.qr(delta.b.double())
    qa, ra = torch.linalg.qr(delta.a.T.double())
    u, s, vh = torch.linalg.svd(delta.scale * rb @ ra.T)
    return (qb @ u).float(), s.float(), (qa @ vh.T).float()


def subspace_overlap(x: LoraDelta, y: LoraDelta, k: int, side: str) -> float:
    """Mean squared cosine of the principal angles between the top-k singular subspaces.

    1 means the two deltas use the same k directions; two random k-dim subspaces of a d-dim space
    score about k/d. `side` is "out" (left singular vectors) or "in" (right).
    """
    ux, _, vx = lowrank_svd(x)
    uy, _, vy = lowrank_svd(y)
    bx, by = (ux, uy) if side == "out" else (vx, vy)
    return float((bx[:, :k].T @ by[:, :k]).pow(2).sum()) / k


def effective_rank(delta: LoraDelta) -> float:
    """exp(entropy) of the normalized singular-value energy, in [1, r]."""
    _, s, _ = lowrank_svd(delta)
    p = s.pow(2) / s.pow(2).sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


def merge_deltas(x: LoraDelta, y: LoraDelta) -> LoraDelta:
    """Exact low-rank form of dense(x) + dense(y) (rank r_x + r_y)."""
    return LoraDelta(
        a=torch.cat([x.a, y.a]), b=torch.cat([x.scale * x.b, y.scale * y.b], dim=1), scale=1.0
    )


def negate(x: LoraDelta) -> LoraDelta:
    return LoraDelta(a=x.a, b=-x.b, scale=x.scale)


class BaseWeights:
    """Lazy reader of base-model linear weights from a local safetensors snapshot."""

    def __init__(self, snapshot: Path):
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
        self._snapshot = snapshot
        self._files = index["weight_map"]

    def get(self, layer: int, module: str) -> torch.Tensor:
        block = "self_attn" if module in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        name = f"model.layers.{layer}.{block}.{module}.weight"
        with safe_open(self._snapshot / self._files[name], framework="pt") as f:
            return f.get_tensor(name).float()


@dataclass(frozen=True)
class NormRow:
    checkpoint: str
    layer: int
    module: str
    norm: float
    relative: float  # norm / ||W|| of the weight the adapter was trained on


def norm_table(
    name: str, deltas: Deltas, base: BaseWeights, under: Deltas | None = None
) -> list[NormRow]:
    """Per (layer, module) delta norms; `under` is the adapter already merged into the weights."""
    rows = []
    for (layer, module), delta in deltas.items():
        w = base.get(layer, module)
        if under is not None and (layer, module) in under:
            w = w + under[(layer, module)].dense()
        rows.append(
            NormRow(
                name, layer, module, frobenius_norm(delta), frobenius_norm(delta) / float(w.norm())
            )
        )
    return rows
