"""Materialize a checkpoint locally: the base model with its LoRA adapters merged in.

Each adapter is merged as training saw it (GRPO ran on a bf16 merge of SFT v2), so the result
matches the served merged checkpoints up to bf16 rounding. `layers` restricts a merge to some
layers, which is how weight patching works.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from interp.checkpoints import Checkpoint, Deltas, load_adapter

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")


def resolve_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_mps_memory(limit_gb: float) -> None:
    """Cap this process's MPS allocations, so an oversized step raises instead of driving the
    shared Mac into swap and a hang (a 4B backward over a 4k-token prefix can ask for 60 GB)."""
    if not torch.backends.mps.is_available():
        return
    total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    torch.mps.set_per_process_memory_fraction(min(limit_gb / total_gb, 1.0))


def load_tokenizer(snapshot: Path):
    return AutoTokenizer.from_pretrained(snapshot)


def load_base_model(snapshot: Path, device: torch.device) -> PreTrainedModel:
    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16)
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def apply_deltas(
    model: PreTrainedModel, deltas: Deltas, layers: Iterable[int] | None = None
) -> None:
    """Add each delta to its linear weight in fp32, rounding once to the weight's dtype."""
    keep = None if layers is None else set(layers)
    for (layer, module), delta in deltas.items():
        if keep is not None and layer not in keep:
            continue
        block = model.model.layers[layer]
        linear = getattr(block.self_attn if module in ATTENTION else block.mlp, module)
        w = linear.weight
        update = delta.dense().to(w.device)
        w.copy_((w.float() + update).to(w.dtype))


def apply_checkpoint(model: PreTrainedModel, ckpt: Checkpoint, adapters_root: Path) -> None:
    for adapter in ckpt.adapters:
        apply_deltas(model, load_adapter(adapters_root, adapter))
