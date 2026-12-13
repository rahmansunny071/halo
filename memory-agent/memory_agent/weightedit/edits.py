"""Edit specs: which LoRA deltas to add to the base, at what per-layer scale, and which gated
steering vectors to add to the residual stream.

A model is `W = W_base + sum_t s_t[layer] * delta_t` for every adapted module, where `delta_t`
is adapter t's `(alpha / r) * B @ A`. SFT adapters are trained on the base and GRPO adapters on
the merged SFT v2, so the trained models are sums of terms:

    base            []
    SFT v2          [sft-v2: 1]
    GRPO step 300   [sft-v2: 1, grpo-b-300: 1]
    ExPO lambda     [sft-v2: 1, grpo-b-300: lambda]   (SFT + lambda (GRPO - SFT))

Specs are JSON, so an agent (or a person) can write them and the CLI can score them.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

N_LAYERS = 36  # Qwen3-4B
ADAPTER_HOME = Path(
    os.environ.get("WEIGHTEDIT_ADAPTERS", Path.home() / "Documents/halo/ondevice-models/adapters")
)
# name -> folder under ADAPTER_HOME, as copied from the private bucket (hf://buckets/<user>/halo-runs)
ADAPTERS: dict[str, str] = {
    "sft-v2": "sft-v2/checkpoint-56",
    "grpo-150": "grpo-main-v2/checkpoint-150",
    "grpo-a-200": "grpo-ab-a/checkpoint-200",
    "grpo-b-200": "grpo-ab-b/checkpoint-200",
    "grpo-b-300": "grpo-ab-b/checkpoint-300",
}
LORA_KEY = re.compile(r"layers\.(\d+)\.(\w+)\.(\w+)\.lora_([AB])\.weight$")


@dataclass(frozen=True)
class DeltaTerm:
    adapter: str
    scale: float | list[float] = 1.0  # one scale, or one per layer

    def layer_scale(self, layer: int) -> float:
        if isinstance(self.scale, list):
            if len(self.scale) != N_LAYERS:
                raise ValueError(
                    f"{self.adapter}: {len(self.scale)} per-layer scales, the model has {N_LAYERS}"
                )
            return float(self.scale[layer])
        return float(self.scale)


@dataclass(frozen=True)
class SteerTerm:
    vector: str  # .npy file of shape [N_LAYERS, hidden] (one direction per layer)
    layer: int
    alpha: float
    normalize: bool = True  # scale the direction to unit norm, so alpha is in residual units


@dataclass(frozen=True)
class EditSpec:
    name: str
    deltas: list[DeltaTerm] = field(default_factory=list)
    steer: list[SteerTerm] = field(default_factory=list)
    note: str = ""  # why this edit (the proposer's rationale)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_dict(cls, raw: dict) -> EditSpec:
        spec = cls(
            name=raw["name"],
            deltas=[DeltaTerm(**d) for d in raw.get("deltas", [])],
            steer=[SteerTerm(**s) for s in raw.get("steer", [])],
            note=raw.get("note", ""),
        )
        validate_spec(spec)
        return spec


def validate_spec(spec: EditSpec) -> None:
    """Raise on an unknown adapter, a wrong-length scale list or a steering layer out of range."""
    for term in spec.deltas:
        if term.adapter not in ADAPTERS:
            raise ValueError(
                f"{spec.name}: unknown adapter {term.adapter!r}; known: {list(ADAPTERS)}"
            )
        term.layer_scale(0)
    for s in spec.steer:
        if not 0 <= s.layer < N_LAYERS:
            raise ValueError(f"{spec.name}: steering layer {s.layer} outside 0..{N_LAYERS - 1}")


def load_specs(path: str | Path) -> list[EditSpec]:
    """A JSON list of specs, or JSONL with one spec per line."""
    text = Path(path).read_text(encoding="utf-8").strip()
    rows = (
        json.loads(text)
        if text.startswith("[")
        else [json.loads(x) for x in text.splitlines() if x.strip()]
    )
    return [EditSpec.from_dict(r) for r in rows]


def adapter_path(name: str) -> Path:
    path = ADAPTER_HOME / ADAPTERS[name]
    if not (path / "adapter_model.safetensors").exists():
        raise FileNotFoundError(
            f"adapter {name} not at {path}; copy it with `hf buckets cp "
            f"hf://buckets/<user>/halo-runs/{ADAPTERS[name]}/adapter_model.safetensors` (and "
            "adapter_config.json), or set WEIGHTEDIT_ADAPTERS"
        )
    return path


def parse_lora_key(key: str) -> tuple[int, str, str] | None:
    """`...layers.12.self_attn.q_proj.lora_A.weight` -> (12, "self_attn.q_proj", "A")."""
    m = LORA_KEY.search(key)
    return (int(m.group(1)), f"{m.group(2)}.{m.group(3)}", m.group(4)) if m else None


def lora_factors(tensors: dict, alpha: float, r: int) -> dict[tuple[int, str], tuple]:
    """(layer, module) -> (B * alpha / r, A), from an adapter's tensors (numpy or MLX arrays)."""
    parts: dict[tuple[int, str], dict[str, object]] = {}
    for key, value in tensors.items():
        parsed = parse_lora_key(key)
        if parsed is None:
            continue
        layer, module, ab = parsed
        parts.setdefault((layer, module), {})[ab] = value
    out = {}
    for where, ab in parts.items():
        if set(ab) != {"A", "B"}:
            raise ValueError(f"adapter module {where} has only lora_{''.join(ab)}")
        out[where] = (ab["B"] * (alpha / r), ab["A"])
    return out


def scan_specs(lambdas: list[float], grpo: str = "grpo-b-300") -> list[EditSpec]:
    """L10.2: SFT v2 + lambda (GRPO - SFT v2), lambda 0 is SFT v2 and 1 is the GRPO checkpoint."""
    return [
        EditSpec(
            name=f"expo-{grpo}-{lam:g}",
            deltas=[DeltaTerm("sft-v2", 1.0), DeltaTerm(grpo, lam)],
            note=f"ExPO/DoTS: SFT v2 + {lam:g} x ({grpo} delta)",
        )
        for lam in lambdas
    ]


REFERENCE_SPECS: dict[str, EditSpec] = {
    "base": EditSpec("base"),
    "sft-v2": EditSpec("sft-v2", [DeltaTerm("sft-v2")]),
    "grpo-150": EditSpec("grpo-150", [DeltaTerm("sft-v2"), DeltaTerm("grpo-150")]),
    "grpo-b-300": EditSpec("grpo-b-300", [DeltaTerm("sft-v2"), DeltaTerm("grpo-b-300")]),
}
