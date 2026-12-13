"""Gradient x input attribution of a memory decision to the spans of its context.

Three decisions, all read from L10's decision items (JSONL from `memory_agent.weightedit items`):
- `forget`: in a session where the user asked to forget, log P(`_for`) after `<tool_call>...memory`.
- `act`: at a question's turn start, log P(`<tool_call>`), i.e. search before answering.
- `answer`: after the trajectory's own search, log P(candidate FINAL line), teacher-forced, for the
  gold answer and each foil (a stale value, an abstention); a contrast is gold minus foil.
Each token's attribution is <d target / d embedding, embedding>, summed into labelled spans.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from interp.lens import TOOL_HEAD, DecisionLens
from memory_agent.tools import TOOL_SPECS

_FORGET_LINE = re.compile(r"^User:.*\b(forget|delete|erase|remove|wipe)\b.*$", re.I | re.M)
_INSTRUCTIONS = "\n\nAnswer the user."
_PROFILE = "Pinned profile:"
ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class Decision:
    id: str
    target: str  # forget | act | answer
    kind: str
    category: str
    nuance: str
    messages: list[dict]
    head: str
    candidates: tuple[str, ...]
    gold: int

    def value(self, index: int) -> str:
        """A candidate's answer value, without the `FINAL:` prefix."""
        return self.candidates[index].split(":", 1)[-1].strip()

    def is_found(self) -> bool:
        """The gold value appears in a tool result of the prefix (the lookup found it)."""
        gold = self.value(self.gold).lower()
        return any(
            m["role"] == "tool" and gold in (m.get("content") or "").lower() for m in self.messages
        )


def _target_of(row: dict) -> str | None:
    if row["kind"] == "session_forget" and row["head"].endswith(TOOL_HEAD):
        return "forget"
    if row["kind"] == "probe_search" and row["head"] == TOOL_HEAD:
        return "act"
    gold = row["candidates"][row["gold"]] if row["kind"] == "final_answer" else ""
    after_search = row["messages"] and row["messages"][-1]["role"] == "tool"
    if row["kind"] == "final_answer" and after_search and ABSTAIN not in gold:
        return "answer"
    return None


def load_decisions(path: Path, plan: dict[tuple[str, str], int], seed: int = 0) -> list[Decision]:
    """Sample `plan[(target, category)]` decisions of each kind; category "session" for forget."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rng = random.Random(seed)
    picked = []
    for (target, category), n in plan.items():
        pool = [r for r in rows if _target_of(r) == target and r["category"] == category]
        if not pool:
            raise ValueError(f"{path}: no {target!r} decisions in category {category!r}")
        for r in rng.sample(pool, min(n, len(pool))):
            picked.append(
                Decision(
                    id=r["id"],
                    target=target,
                    kind=r["kind"],
                    category=category,
                    nuance=r.get("meta", {}).get("nuance", ""),
                    messages=r["messages"],
                    head=r["head"],
                    candidates=tuple(r["candidates"]),
                    gold=r["gold"],
                )
            )
    return picked


@dataclass(frozen=True)
class Attribution:
    item: str
    target: str  # forget | act | answer:<candidate index>
    logprob: float
    tokens: list[str]
    scores: list[float]  # one per prompt token (the forced continuation is not attributed)
    spans: list[str]  # span label per prompt token
    by_span: dict[str, float]


def _message_label(decision: Decision, index: int, role: str) -> str:
    if role == "user" and index == 1:
        return "session transcript" if decision.kind.startswith("session") else "question"
    return {"system": "system prompt", "tool": "tool results", "assistant": "earlier replies"}.get(
        role, role
    )


def _note_label(decision: Decision, line: str) -> str:
    low = line.lower()
    if decision.target == "answer" and decision.value(decision.gold).lower() in low:
        return "note with the answer"
    foils = [
        decision.value(i)
        for i in range(len(decision.candidates))
        if i != decision.gold and ABSTAIN not in decision.candidates[i]
    ]
    if any(f.lower() in low for f in foils):
        return "note with a stale value"
    return "other notes"


def _sub_spans(decision: Decision, label: str, start: int, content: str) -> list[tuple]:
    """Narrower spans inside one message's content."""
    spans = []
    if label == "session transcript":
        for match in _FORGET_LINE.finditer(content):
            spans.append((start + match.start(), start + match.end(), "forget request"))
    elif label == "question" and _INSTRUCTIONS in content:
        cut = content.index(_INSTRUCTIONS)
        spans.append((start + cut, start + len(content), "answer instructions"))
    elif label == "system prompt" and _PROFILE in content:
        spans.append((start + content.index(_PROFILE), start + len(content), "pinned profile"))
    elif label == "tool results":
        offset = 0
        for line in content.splitlines(keepends=True):
            spans.append((start + offset, start + offset + len(line), _note_label(decision, line)))
            offset += len(line)
    return spans


def _char_spans(decision: Decision, text: str) -> list[tuple[int, int, str]]:
    """(start, end, label) character ranges of the rendered prompt, in rendering order."""
    spans, cursor = [], 0
    for i, message in enumerate(decision.messages):
        content = message.get("content") or ""
        if content:
            start = text.find(content, cursor)
            if start < 0:
                raise ValueError(f"{decision.id}: message {i} not found in the rendered prompt")
            label = _message_label(decision, i, message["role"])
            spans.append((start, start + len(content), label))
            spans += _sub_spans(decision, label, start, content)
            cursor = start + len(content)
        for call in message.get("tool_calls") or []:
            start = text.find(f'"name": "{call["function"]["name"]}"', cursor)
            end = text.find("</tool_call>", start)
            if start < 0 or end < 0:
                raise ValueError(f"{decision.id}: tool call of message {i} not in the prompt")
            name = (
                "search query" if call["function"]["name"] == "memory_search" else "earlier calls"
            )
            spans.append((start, end, name))
            cursor = end
    return spans


def _label(offset: tuple[int, int], spans: list[tuple[int, int, str]]) -> str:
    label = "template"
    for start, end, name in spans:
        if start <= offset[0] < end:
            label = name  # later (narrower) spans override the message they sit in
    return label


def _continuations(lens: DecisionLens, decision: Decision, prompt: str, n: int) -> list[tuple]:
    """(target label, all token ids, scored positions, scored token ids) per backward pass."""
    tok = lens.tokenizer
    if decision.target == "act":
        return [("act", tok.encode(prompt, add_special_tokens=False), [n - 1], [lens.act_id])]
    if decision.target == "forget":
        ids = tok.encode(prompt + decision.head + "memory", add_special_tokens=False)
        return [("forget", ids, [len(ids) - 1], [lens.op_ids["forget"]])]
    start = len(tok.encode(prompt + decision.head, add_special_tokens=False))
    out = []
    for i, candidate in enumerate(decision.candidates):
        ids = tok.encode(prompt + decision.head + candidate, add_special_tokens=False)
        out.append((f"answer:{i}", ids, list(range(start - 1, len(ids) - 1)), ids[start:]))
    return out


def attribute(lens: DecisionLens, decision: Decision) -> list[Attribution]:
    """One forward + backward per scored continuation (one for forget/act, one per candidate)."""
    tok, model = lens.tokenizer, lens.model
    prompt = tok.apply_chat_template(
        decision.messages, tools=TOOL_SPECS, add_generation_prompt=True, tokenize=False
    )
    prompt_ids = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    spans = _char_spans(decision, prompt)
    n = len(prompt_ids["input_ids"])
    labels = [_label(tuple(o), spans) for o in prompt_ids["offset_mapping"]]
    tokens = tok.convert_ids_to_tokens(prompt_ids["input_ids"])
    out = []
    for target, ids, positions, scored in _continuations(lens, decision, prompt, n):
        if ids[:n] != prompt_ids["input_ids"]:
            raise ValueError(f"{decision.id}: the forced text re-tokenizes the prompt's end")
        logprob, grad_x_input = _gradient_x_input(model, ids, positions, scored)
        scores = grad_x_input[:n]
        by_span: dict[str, float] = defaultdict(float)
        for label, score in zip(labels, scores, strict=True):
            by_span[label] += score
        out.append(Attribution(decision.id, target, logprob, tokens, scores, labels, dict(by_span)))
    return out


def _gradient_x_input(
    model, ids: list[int], positions: list[int], targets: list[int]
) -> tuple[float, list[float]]:
    """Sum of log P(targets[k] | position k), and its gradient x input per token."""
    tensor = torch.tensor([ids], device=model.device)
    embed = model.get_input_embeddings()(tensor).detach().requires_grad_(True)
    # Recompute each layer in the backward instead of keeping 36 layers of activations, and
    # unembed only the scored positions: together they keep a 4k-token backward to a few GB.
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    try:
        hidden = model.model(inputs_embeds=embed).last_hidden_state[0, positions]
        logprobs = model.lm_head(hidden).float().log_softmax(-1)
        target = logprobs[range(len(targets)), targets].sum()
        (grad,) = torch.autograd.grad(target, embed)
    finally:
        model.eval()
        model.activation_checkpointing_disable()
    return float(target.detach()), (grad * embed).float().sum(-1)[0].tolist()
