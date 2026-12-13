"""Select ConvoMem items per split and plan their episodes, writing ids only.

An `EpisodePlan` names one ConvoMem item, the filler conversations mixed around its evidence
(same persona, capped in length), and the session dates. `build_episode` joins a plan with
ConvoMem text and any augmentations into a schema `Episode`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import random
from collections import Counter
from collections.abc import Iterable

from convomem_arena.data import CATEGORIES, mix, round_robin
from pydantic import BaseModel, ConfigDict

from memory_agent.data.convomem import (
    ConvoMemReader,
    ItemRef,
    assign_split,
    convomem_probe,
    persona_name,
    to_session,
)
from memory_agent.schema import Episode, Probe, SourceRef
from memory_agent.text import normalize

START_DATE = dt.date(2025, 1, 6)
SPLITS = ("train", "dev", "test", "benchmark")


class SessionPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    convomem_id: str
    kind: str  # "evidence" or "filler"
    date: str
    max_messages: int | None = None


class EpisodePlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    split: str
    persona: str
    item: str  # ItemRef.id
    category: str
    sessions: list[SessionPlan]
    probe_date: str
    history_messages: int


def split_personas(reader: ConvoMemReader, seed: int) -> dict[str, list[str]]:
    """Every persona file that has evidence, grouped by split."""
    personas = {
        p
        for category, (_, counts) in CATEGORIES.items()
        for n in counts
        for p in reader.persona_files(category, n)
    }
    grouped: dict[str, list[str]] = {split: [] for split in SPLITS}
    for persona in sorted(personas):
        grouped[assign_split(persona, seed)].append(persona)
    return grouped


def _dates(rng: random.Random, count: int) -> tuple[list[str], str]:
    day = START_DATE + dt.timedelta(days=rng.randint(0, 600))
    dates = []
    for _ in range(count):
        dates.append(day.isoformat())
        day += dt.timedelta(days=rng.randint(1, 6))
    return dates, day.isoformat()


def plan_episode(
    reader: ConvoMemReader,
    ref: ItemRef,
    split: str,
    seed: int,
    min_sessions: int = 4,
    max_sessions: int = 8,
    max_filler_messages: int | None = 12,
) -> EpisodePlan:
    rng = random.Random(f"{seed}:{ref.id}")
    item = reader.item(ref)
    total = max(len(item.conversations), rng.randint(min_sessions, max_sessions))
    filler = reader.filler(ref.persona_file)
    mixed, positions = mix(item.conversations, filler, total, rng)
    evidence_slots = set(positions)
    dates, probe_date = _dates(rng, len(mixed))
    sessions = []
    messages = 0
    for slot, (conversation, date) in enumerate(zip(mixed, dates, strict=True)):
        is_evidence = slot in evidence_slots
        cap = None if is_evidence else max_filler_messages
        messages += min(len(conversation.messages), cap or len(conversation.messages))
        sessions.append(
            SessionPlan(
                convomem_id=conversation.id,
                kind="evidence" if is_evidence else "filler",
                date=date,
                max_messages=cap,
            )
        )
    episode_id = "cm-" + hashlib.sha1(f"{seed}:{ref.id}".encode()).hexdigest()[:12]
    return EpisodePlan(
        id=episode_id,
        split=split,
        persona=persona_name(ref.persona_file),
        item=ref.id,
        category=ref.category,
        sessions=sessions,
        probe_date=probe_date,
        history_messages=messages,
    )


def select_items(
    reader: ConvoMemReader, personas: Iterable[str], per_category: int, seed: int
) -> list[ItemRef]:
    """Up to `per_category` items of each category from these personas, spread over evidence
    counts round-robin, with exact-duplicate questions dropped."""
    allowed = set(personas)
    chosen: list[ItemRef] = []
    seen_questions: set[str] = set()
    for category, (_, counts) in CATEGORIES.items():
        streams = []
        for n in counts:
            rng = random.Random(f"{seed}:{category}:{n}")
            files = [p for p in reader.persona_files(category, n) if p in allowed]
            rng.shuffle(files)
            streams.append(_items_of(reader, category, n, files, rng))
        taken = 0
        for item in round_robin(streams):
            if taken >= per_category:
                break
            key = normalize(item.question)
            if key in seen_questions:
                continue
            seen_questions.add(key)
            chosen.append(ItemRef.of(item))
            taken += 1
    return chosen


def _items_of(reader, category, n, files, rng):
    """Items of one evidence folder, one persona at a time in turn, so every persona is used."""
    yield from round_robin([_persona_items(reader, category, n, f, rng) for f in files])


def _persona_items(reader, category, n, persona_file, rng):
    items = list(reader.items(category, n, persona_file))
    rng.shuffle(items)
    yield from items


def plan_split(
    reader: ConvoMemReader, split: str, episodes: int, seed: int, **plan_kwargs
) -> list[EpisodePlan]:
    """Plans for one split, balanced over the six categories, shortest histories first."""
    personas = split_personas(reader, seed)[split]
    per_category = -(-episodes // len(CATEGORIES))
    refs = select_items(reader, personas, per_category, seed)
    plans = [plan_episode(reader, ref, split, seed, **plan_kwargs) for ref in refs]
    plans.sort(key=lambda p: (p.history_messages, p.id))
    return plans


def category_counts(plans: Iterable[EpisodePlan]) -> Counter:
    return Counter(p.category for p in plans)


def build_episode(
    reader: ConvoMemReader,
    plan: EpisodePlan,
    extra_probes: Iterable[Probe] = (),
    generated_with: Iterable[str] = (),
) -> Episode:
    """Join a plan with ConvoMem text into an `Episode` (the item's own probe first)."""
    ref = ItemRef.parse(plan.item)
    item = reader.item(ref)
    evidence = {c.id: c for c in item.conversations}
    filler = reader.filler_by_id(ref.persona_file)
    sessions = []
    for i, s in enumerate(plan.sessions):
        conversation = evidence[s.convomem_id] if s.kind == "evidence" else filler[s.convomem_id]
        origin = "convomem_evidence" if s.kind == "evidence" else "convomem_filler"
        sessions.append(to_session(conversation, f"s{i + 1}", s.date, origin, s.max_messages))
    probes = [convomem_probe(item, "cm", plan.probe_date), *extra_probes]
    return Episode(
        id=plan.id,
        split=plan.split,
        sessions=sessions,
        probes=probes,
        source=SourceRef(convomem_items=[plan.item], persona=plan.persona),
        convomem_category=plan.category,
        generated_with=sorted(set(generated_with)),
    )
