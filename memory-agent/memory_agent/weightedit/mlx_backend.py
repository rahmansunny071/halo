"""Qwen3-4B in MLX (bf16) on the Mac: apply an edit spec, score decision items, read activations.

Weights are edited in place from a kept copy of the base, so switching specs costs a few
seconds and no reload. Scoring reuses the KV cache across items that share a prefix (the system
prompt and tool specs, and the slots of one session), trimming back to the shared part.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Iterable
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from memory_agent.tools import TOOL_SPECS
from memory_agent.weightedit.edits import (
    EditSpec,
    adapter_path,
    lora_factors,
    validate_spec,
)
from memory_agent.weightedit.items import DecisionItem
from memory_agent.weightedit.proxy import ItemScore, score_from_logprobs

logger = logging.getLogger(__name__)

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Unified-memory cap for the scorer: weights + base copy are ~16 GB; the default leaves room for
# the OS and other jobs on a 48 GB Mac (two uncapped model jobs restarted it).
MAX_GB = float(os.environ.get("WEIGHTEDIT_MAX_GB", "24"))
CACHE_GB = 1.0
DECISION_LEAD = 3  # tokens of "<|im_start|>assistant\n" that count as decision tokens for steering


class SteeredLayer(nn.Module):
    """A decoder layer that adds `alpha * v` to its output at positions >= `gate_start`
    (absolute), and can record its output at the last position."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.vector: mx.array | None = None
        self.gate_start = 0
        self.record = False
        self.recorded: mx.array | None = None

    def __call__(self, h: mx.array, mask, cache):
        offset = cache.offset if cache is not None else 0
        out = self.inner(h, mask, cache)
        if self.vector is not None:
            pos = mx.arange(offset, offset + out.shape[1])
            gate = (pos >= self.gate_start).astype(out.dtype)[None, :, None]
            out = out + gate * self.vector.astype(out.dtype)
        if self.record:
            self.recorded = out[0, -1].astype(mx.float32)
        return out


class MLXScorer:
    def __init__(self, base_model: str = BASE_MODEL, max_gb: float = MAX_GB) -> None:
        mx.set_memory_limit(int(max_gb * 2**30))
        mx.set_cache_limit(int(CACHE_GB * 2**30))
        self.model, self.tokenizer = load(base_model)
        layers = self.model.model.layers
        for i, layer in enumerate(layers):
            layers[i] = SteeredLayer(layer)
        self.layers: list[SteeredLayer] = layers
        self.originals: dict[tuple[int, str], mx.array] = {}
        self.factors: dict[str, dict[tuple[int, str], tuple[mx.array, mx.array]]] = {}
        self.spec: EditSpec | None = None
        self.tool_call_id = self.tokenizer.encode("<tool_call>", add_special_tokens=False)[0]

    # ------------------------------------------------------------------ edits

    def _module(self, layer: int, name: str) -> nn.Module:
        module = self.layers[layer].inner
        for part in name.split("."):
            module = getattr(module, part)
        return module

    def _adapter(self, name: str) -> dict[tuple[int, str], tuple[mx.array, mx.array]]:
        if name not in self.factors:
            path = adapter_path(name)
            config = _read_json(path / "adapter_config.json")
            tensors = mx.load(str(path / "adapter_model.safetensors"))
            self.factors[name] = {
                k: (b.astype(mx.float32), a.astype(mx.float32))
                for k, (b, a) in lora_factors(tensors, config["lora_alpha"], config["r"]).items()
            }
        return self.factors[name]

    def apply_spec(self, spec: EditSpec) -> None:
        """Set every adapted weight to base + the spec's scaled deltas; set the steering."""
        validate_spec(spec)
        touched: dict[tuple[int, str], list[tuple[float, tuple[mx.array, mx.array]]]] = {}
        for term in spec.deltas:
            for where, ba in self._adapter(term.adapter).items():
                touched.setdefault(where, []).append((term.layer_scale(where[0]), ba))
        for where in set(touched) | set(self.originals):
            module = self._module(*where)
            if where not in self.originals:
                self.originals[where] = mx.array(module.weight)
            weight = self.originals[where].astype(mx.float32)
            for scale, (b, a) in touched.get(where, []):
                if scale:
                    weight = weight + scale * (b @ a)
            module.weight = weight.astype(self.originals[where].dtype)
            mx.eval(module.weight)
        mx.clear_cache()
        for layer in self.layers:
            layer.vector = None
        for s in spec.steer:
            vec = mx.array(np.load(s.vector)[s.layer].astype(np.float32))
            if s.normalize:
                vec = vec / mx.linalg.norm(vec)
            current = self.layers[s.layer].vector
            add = s.alpha * vec
            self.layers[s.layer].vector = add if current is None else current + add
        self.spec = spec

    # ------------------------------------------------------------------ tokens

    def prompt_ids(self, item: DecisionItem) -> tuple[list[int], int]:
        """Token ids of the chat prefix plus the forced head, and the prefix's own length."""
        text = self.tokenizer.apply_chat_template(
            item.messages, tools=TOOL_SPECS, add_generation_prompt=True, tokenize=False
        )
        prompt = self.tokenizer.encode(text, add_special_tokens=False)
        head = self.tokenizer.encode(item.head, add_special_tokens=False) if item.head else []
        return prompt + head, len(prompt)

    # ------------------------------------------------------------------ forward

    def _logits(self, hidden: mx.array) -> mx.array:
        if self.model.args.tie_word_embeddings:
            out = self.model.model.embed_tokens.as_linear(hidden)
        else:
            out = self.model.lm_head(hidden)
        return out.astype(mx.float32)

    def score(self, items: Iterable[DecisionItem], progress_every: int = 200) -> list[ItemScore]:
        prepared = [(item, *self.prompt_ids(item)) for item in items]
        order = sorted(range(len(prepared)), key=lambda i: prepared[i][1])
        cache = make_prompt_cache(self.model)
        cached: list[int] = []
        results: dict[int, ItemScore] = {}
        for n, idx in enumerate(order):
            item, ids, n_prompt = prepared[idx]
            gate = max(0, n_prompt - DECISION_LEAD)
            keep = _common_prefix(cached, ids)
            keep = min(keep, len(ids) - 1, n_prompt - 1 if item.act else len(ids))
            if any(layer.vector is not None for layer in self.layers):
                keep = min(keep, gate)
            trim_prompt_cache(cache, len(cached) - keep)
            for layer in self.layers:
                layer.gate_start = gate
            hidden = self.model.model(mx.array([ids[keep:]]), cache=cache)
            cached = list(ids)
            last = _log_softmax(self._logits(hidden[0, -1]))
            p_tool = None
            if item.act:
                at = n_prompt - 1 - keep
                p_tool = float(mx.softmax(self._logits(hidden[0, at]))[self.tool_call_id])
            logprobs = []
            for cand in item.candidates:
                cand_ids = self.tokenizer.encode(cand, add_special_tokens=False)
                total = float(last[cand_ids[0]])
                if len(cand_ids) > 1:
                    h = self.model.model(mx.array([cand_ids[:-1]]), cache=cache)
                    lps = _log_softmax(self._logits(h[0]))
                    total += float(
                        mx.sum(lps[mx.arange(len(cand_ids) - 1), mx.array(cand_ids[1:])])
                    )
                    trim_prompt_cache(cache, len(cand_ids) - 1)
                logprobs.append(total)
            results[idx] = score_from_logprobs(item, logprobs, p_tool)
            if progress_every and (n + 1) % progress_every == 0:
                logger.info("scored %d/%d items", n + 1, len(prepared))
        return [results[i] for i in range(len(prepared))]

    def export(self, out_dir: str | Path, shard_bytes: int = 4 << 30) -> Path:
        """Save the edited model as bf16 HF safetensors with the base's config and tokenizer, for
        vLLM. Raises if the spec steers: a gated residual addition has no weight to live in."""
        if self.spec is None or self.spec.steer:
            raise ValueError(
                "export needs an applied spec without steering (vLLM serves weights only)"
            )
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        weights = {k.replace(".inner.", "."): v for k, v in tree_flatten(self.model.parameters())}
        shards: list[dict[str, mx.array]] = [{}]
        size = 0
        for key in sorted(weights):
            nbytes = weights[key].nbytes
            if size + nbytes > shard_bytes and shards[-1]:
                shards.append({})
                size = 0
            shards[-1][key] = weights[key]
            size += nbytes
        index = {}
        for n, shard in enumerate(shards, 1):
            name = f"model-{n:05d}-of-{len(shards):05d}.safetensors"
            mx.save_safetensors(str(out / name), shard, metadata={"format": "pt"})
            index.update(dict.fromkeys(shard, name))
        total = sum(v.nbytes for v in weights.values())
        (out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total}, "weight_map": index}, indent=1)
        )
        base = Path(snapshot_download(BASE_MODEL, allow_patterns=["*.json", "*.txt", "*.jinja"]))
        for f in base.iterdir():
            if f.suffix in {".json", ".txt", ".jinja"} and f.name != "model.safetensors.index.json":
                shutil.copy(f, out / f.name)
        (out / "weightedit_spec.json").write_text(self.spec.to_json())
        return out

    def activations(self, items: Iterable[DecisionItem]) -> np.ndarray:
        """Each layer's output at the last token of prompt + head: [n_items, n_layers, hidden]."""
        rows = []
        for layer in self.layers:
            layer.record = True
        try:
            for item in items:
                ids, _ = self.prompt_ids(item)
                self.model.model(mx.array([ids]))
                rows.append(np.stack([np.array(layer.recorded) for layer in self.layers]))
        finally:
            for layer in self.layers:
                layer.record = False
                layer.recorded = None
        return np.stack(rows)


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _read_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _log_softmax(logits: mx.array) -> mx.array:
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)
