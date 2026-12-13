"""convomem-memops: our augmentations as a CC-BY-4.0 overlay, and the loader that joins it back.

Overlay rows are `Augmentation`s (our inserted turns, probes and checks, keyed by ConvoMem item
id) and carry no ConvoMem text. `join` rebuilds full episodes from episode plans, the overlay and
a ConvoMem reader at use time.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from openai import OpenAI, OpenAIError

from memory_agent.agents import Meter
from memory_agent.data.augment import Augmentation, Item, apply_insertions
from memory_agent.data.convomem import ConvoMemReader
from memory_agent.data.select import EpisodePlan, build_episode
from memory_agent.schema import Episode

OVERLAY_LICENSE = "CC-BY-4.0"
SMOOTH_PROMPT = (
    "Rewrite this message a user sends to their personal assistant in your own words, the way a "
    "real person would type it in a chat. Change the wording and sentence structure; do not just "
    "add an opener such as 'Oh,', 'By the way' or 'Just so you know'. Any tone is fine: terse, "
    "chatty, or offhand. Keep the meaning exactly, including any request to forget something, "
    "any correction, and anything hypothetical, and keep every name, number, code, date and "
    "place exactly as written. Reply with the rewritten message only.\n\n"
    "Message: {line}"
)


def write_jsonl(rows: Iterable, path: str | Path) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_plans(path: str | Path) -> list[EpisodePlan]:
    with open(path, encoding="utf-8") as f:
        return [EpisodePlan.model_validate_json(line) for line in f if line.strip()]


def read_overlay(path: str | Path) -> list[Augmentation]:
    with open(path, encoding="utf-8") as f:
        return [Augmentation.model_validate_json(line) for line in f if line.strip()]


def read_items(path: str | Path) -> list[Item]:
    with open(path, encoding="utf-8") as f:
        return [Item.model_validate_json(line) for line in f if line.strip()]


def join(
    reader: ConvoMemReader, plans: Iterable[EpisodePlan], overlay: Iterable[Augmentation]
) -> list[Episode]:
    """Episodes with their augmentations applied; a plan without overlay rows stays as is."""
    by_episode: dict[str, list[Augmentation]] = {}
    for aug in overlay:
        by_episode.setdefault(aug.episode_id, []).append(aug)
    episodes = []
    for plan in plans:
        augs = by_episode.get(plan.id, [])
        base = build_episode(
            reader,
            plan,
            extra_probes=[
                p.model_copy(update={"id": f"{a.nuance}:{p.id}"}) for a in augs for p in a.probes
            ],
            generated_with=[m for a in augs for m in a.generated_with],
        )
        sessions = apply_insertions(base.sessions, augs)
        episodes.append(base.model_copy(update={"sessions": sessions}))
    return episodes


class OpenAISmoother:
    """Rewords inserted lines with an open-weight model on an OpenAI-compatible API (Nebius).

    A failed call keeps the template line (`smooth` sees an empty reply). `meter`, when given,
    guards each call and logs its cost (see `budget.SpendMeter`).
    """

    def __init__(
        self,
        model: str,
        client: OpenAI,
        temperature: float = 1.0,
        meter: Meter | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self.name = model
        self.client = client
        self.temperature = temperature
        self.meter = meter
        self.max_tokens = max_tokens
        self.calls = 0
        self.failures = 0

    def smooth(self, line: str, before: str, after: str) -> str:
        if self.meter:
            self.meter.check()
        self.calls += 1
        try:
            response = self.client.chat.completions.create(
                model=self.name,
                messages=[{"role": "user", "content": SMOOTH_PROMPT.format(line=line)}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except OpenAIError:
            self.failures += 1
            return ""
        if self.meter and response.usage:
            self.meter.add(response.usage.prompt_tokens, response.usage.completion_tokens)
        return (response.choices[0].message.content or "").strip().strip('"')
