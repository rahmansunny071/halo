"""Decision-point logit lens: at every layer, which memory op the residual stream already favours.

Items are L10's decision items (`python -m memory_agent.weightedit items`, JSONL with `messages`,
`head`, `kind`, ...). For each item the prompt is the chat prefix, the forced head (which ends in
an open tool call) and the token `memory`; the readout is the next-token distribution over the op
tokens, decoded at every layer through the final norm and unembedding. Items whose head opens the
turn also get the turn-start readout of `<tool_call>` (act now vs answer or stop).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import PreTrainedModel

from memory_agent.tools import TOOL_SPECS

OPS = {"save": "_save", "update": "_update", "forget": "_for", "search": "_search"}
TOOL_HEAD = '<tool_call>\n{"name": "'
LENS_KINDS = ("session_forget", "session_noforget", "probe_search")


@dataclass(frozen=True)
class LensItem:
    id: str
    kind: str
    source: str
    messages: list[dict]
    head: str


@dataclass(frozen=True)
class LensReadout:
    item: str
    kind: str
    source: str
    op_probs: list[dict[str, float]]  # per layer (1..L), P(op token) over the full vocabulary
    act_probs: list[float] | None  # per layer, P(<tool_call>) at the turn start


def load_lens_items(path: Path, per_kind: int, seed: int = 0) -> list[LensItem]:
    """Up to `per_kind` items of each lens kind, sampled with a fixed seed."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rng = random.Random(seed)
    items = []
    for kind in LENS_KINDS:
        mine = [r for r in rows if r["kind"] == kind and r["head"].endswith(TOOL_HEAD)]
        if not mine:
            raise ValueError(f"{path}: no {kind!r} items ending in an open tool call")
        for r in rng.sample(mine, min(per_kind, len(mine))):
            items.append(LensItem(r["id"], kind, r["source"], r["messages"], r["head"]))
    return items


def _single_token(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is {len(ids)} tokens for this tokenizer; the lens needs one")
    return ids[0]


class DecisionLens:
    """Runs the lens for one loaded model; reuse it across items of the same checkpoint."""

    def __init__(self, model: PreTrainedModel, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.op_ids = {op: _single_token(tokenizer, tok) for op, tok in OPS.items()}
        self.act_id = _single_token(tokenizer, "<tool_call>")

    def encode(self, item: LensItem) -> tuple[torch.Tensor, int | None]:
        """Token ids of prompt + head + "memory", and the turn-start position (or None)."""
        prompt = self.tokenizer.apply_chat_template(
            item.messages, tools=TOOL_SPECS, add_generation_prompt=True, tokenize=False
        )
        start = len(self.tokenizer.encode(prompt, add_special_tokens=False)) - 1
        ids = self.tokenizer.encode(prompt + item.head + "memory", add_special_tokens=False)
        return torch.tensor([ids]), start if item.head == TOOL_HEAD else None

    @torch.no_grad()
    def readout(self, item: LensItem) -> LensReadout:
        ids, start = self.encode(item)
        device = self.model.device
        out = self.model.model(input_ids=ids.to(device), output_hidden_states=True)
        positions = [ids.shape[1] - 1] + ([start] if start is not None else [])
        # hidden_states[0] is the embedding; the last entry already carries the final norm.
        layers = out.hidden_states[1:]
        op_probs, act_probs = [], []
        for i, h in enumerate(layers):
            h = h[0, positions]
            if i < len(layers) - 1:
                h = self.model.model.norm(h)
            probs = self.model.lm_head(h).float().softmax(-1)
            op_probs.append({op: float(probs[0, t]) for op, t in self.op_ids.items()})
            if start is not None:
                act_probs.append(float(probs[1, self.act_id]))
        return LensReadout(item.id, item.kind, item.source, op_probs, act_probs or None)
