"""Weight patching: put one checkpoint's RL delta into a subset of layers of another and see which
layers carry a behaviour (here: choosing `memory_forget` when the user asked to forget).

Patching weights rather than activations follows from the checkpoints being LoRA deltas: a
layer's patch is exactly that layer's share of what RL learned.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from transformers import PreTrainedModel

from interp.checkpoints import Deltas
from interp.lens import DecisionLens, LensItem
from interp.models import ATTENTION, apply_deltas


@dataclass(frozen=True)
class PatchResult:
    label: str
    layers: tuple[int, ...]
    modules: tuple[str, ...]
    item: str
    op_share: dict[str, float]  # final-layer P(op) renormalized over the four op tokens


def _linear(model: PreTrainedModel, layer: int, module: str) -> torch.nn.Linear:
    block = model.model.layers[layer]
    return getattr(block.self_attn if module in ATTENTION else block.mlp, module)


def build_patch_sets(layers: int, width: int) -> list[tuple[str, tuple[int, ...]]]:
    """No layers, every contiguous band of `width` layers, then all layers."""
    bands = [
        (f"layers {i}-{min(i + width, layers) - 1}", tuple(range(i, min(i + width, layers))))
        for i in range(0, layers, width)
    ]
    return [("none", ()), *bands, ("all", tuple(range(layers)))]


def _share(probs: dict[str, float]) -> dict[str, float]:
    total = sum(probs.values())
    return {op: p / total for op, p in probs.items()}


@torch.no_grad()
def run_weight_patching(
    model: PreTrainedModel,
    lens: DecisionLens,
    delta: Deltas,
    patch_sets: Iterable[tuple[str, tuple[int, ...]]],
    items: list[LensItem],
    modules: tuple[str, ...] | None = None,
) -> list[PatchResult]:
    """For each patch set, add `delta` on those layers (and `modules`), read every item, restore.

    The touched weights are restored from an exact copy, so patch sets never contaminate each
    other through bf16 rounding.
    """
    picked = {k: d for k, d in delta.items() if modules is None or k[1] in modules}
    saved = {k: _linear(model, *k).weight.detach().clone() for k in picked}
    used = tuple(sorted({m for _, m in picked}))
    results = []
    for label, layers in patch_sets:
        apply_deltas(model, picked, layers=layers)
        for item in items:
            final = lens.readout(item).op_probs[-1]
            results.append(PatchResult(label, layers, used, item.id, _share(final)))
        for k, w in saved.items():
            _linear(model, *k).weight.copy_(w)
    return results
