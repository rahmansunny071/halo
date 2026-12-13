"""The memory agent's checkpoint lineage and the LoRA deltas that define each checkpoint.

Every trained checkpoint is the base model plus a stack of LoRA adapters: SFT adapters sit on the
base, GRPO adapters sit on the merged SFT v2 model. Adapters live under one local root laid out as
the `halo-runs` bucket is (`<run>/checkpoint-<step>/adapter_*.{json,safetensors}`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"  # the revision SFT trained on
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_KEY = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")


@dataclass(frozen=True)
class Checkpoint:
    """One point in the training lineage; `adapters` stack on the base model in order."""

    name: str
    adapters: tuple[str, ...]
    stage: str  # base | sft | grpo
    branch: str  # base | sft | main | a | b
    step: int  # GRPO step (0 for base and SFT)
    eval_dir: str  # results/evals/<eval_dir>/seed*/ holds its test-split eval


SFT_V2 = "sft-v2/checkpoint-56"


def _grpo(run: str, branch: str, step: int, eval_dir: str = "") -> Checkpoint:
    return Checkpoint(
        name=f"grpo-{branch}-{step}",
        adapters=(SFT_V2, f"{run}/checkpoint-{step}"),
        stage="grpo",
        branch=branch,
        step=step,
        eval_dir=eval_dir,
    )


CHECKPOINTS: tuple[Checkpoint, ...] = (
    Checkpoint("base", (), "base", "base", 0, "eval-base-test"),
    Checkpoint("sft-v1", ("sft-v1/checkpoint-66",), "sft", "sft", 0, "eval-sft-v1-test"),
    Checkpoint("sft-v2", (SFT_V2,), "sft", "sft", 0, "eval-sft-v2-test"),
    *(
        _grpo("grpo-main-v2", "main", s, f"eval-grpo-v2-{s}-test")
        for s in (25, 50, 75, 100, 125, 150)
    ),
    _grpo("grpo-ab-a", "a", 175),
    _grpo("grpo-ab-a", "a", 200, "eval-grpo-ab-a-test"),
    _grpo("grpo-ab-b", "b", 175),
    _grpo("grpo-ab-b", "b", 200, "eval-grpo-ab-b-test"),
    *(_grpo("grpo-ab-b", "b", s) for s in (225, 250, 275)),
    _grpo("grpo-ab-b", "b", 300, "eval-grpo-ab-b-300-test"),
)
BY_NAME = {c.name: c for c in CHECKPOINTS}


def get_checkpoint(name: str) -> Checkpoint:
    if name not in BY_NAME:
        raise KeyError(f"unknown checkpoint {name!r}; known: {', '.join(BY_NAME)}")
    return BY_NAME[name]


def grpo_lineage(branch: str) -> list[Checkpoint]:
    """GRPO checkpoints in step order along one branch, the shared main run included."""
    picked = [c for c in CHECKPOINTS if c.stage == "grpo" and c.branch in ("main", branch)]
    return sorted(picked, key=lambda c: c.step)


@dataclass(frozen=True)
class LoraDelta:
    """The effective weight change `scale * B @ A` of one module, kept in low-rank form."""

    a: torch.Tensor  # r x in
    b: torch.Tensor  # out x r
    scale: float

    def dense(self) -> torch.Tensor:
        return self.scale * (self.b @ self.a)


Deltas = dict[tuple[int, str], LoraDelta]


def load_adapter(root: Path, adapter: str) -> Deltas:
    """Read one PEFT LoRA adapter into float32 per-(layer, module) deltas."""
    folder = root / adapter
    config = json.loads((folder / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("use_dora"):
        raise ValueError(f"{adapter}: rsLoRA/DoRA adapters need their own scale; not supported")
    scale = config["lora_alpha"] / config["r"]
    parts: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for key, tensor in load_file(folder / "adapter_model.safetensors").items():
        match = _KEY.search(key)
        if match is None:
            raise ValueError(f"{adapter}: unexpected tensor {key}")
        layer, module, side = int(match[1]), match[2], match[3]
        parts.setdefault((layer, module), {})[side] = tensor.float()
    return {k: LoraDelta(p["A"], p["B"], scale) for k, p in sorted(parts.items())}


def resolve_base_snapshot(offline: bool) -> Path:
    """Local folder of the base model's weights, config and tokenizer at the pinned revision."""
    return Path(
        snapshot_download(
            BASE_MODEL,
            revision=BASE_REVISION,
            allow_patterns=["*.json", "*.safetensors", "*.txt"],
            local_files_only=offline,
        )
    )
