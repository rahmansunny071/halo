"""The episode schema: the one contract between the data lane, the environment and the scorer.

An `Episode` is one user: dated `Session`s streamed in order, then `Probe`s, each with a `Check`
that code can score from the model's `FINAL:` line and the final store. Episodes are JSONL rows
(`load_episodes` / `dump_episodes`).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1

ProbeCategory = Literal["recall", "update", "forget", "proactive", "abstain"]
PROBE_CATEGORIES: tuple[str, ...] = ("recall", "update", "forget", "proactive", "abstain")
AbstainReason = Literal["never_said", "forgotten"]
Split = Literal["train", "dev", "test", "benchmark", "fixture", "external"]
SessionOrigin = Literal[
    "convomem_evidence", "convomem_filler", "augmented", "synthetic", "external"
]


class Turn(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    text: str
    inserted: bool = False  # our text, added to a ConvoMem conversation by augmentation


class Session(BaseModel):
    """One past conversation, shown to the model once and never again."""

    model_config = ConfigDict(frozen=True)

    id: str
    date: str  # ISO date; the store's clock while this session runs
    turns: list[Turn]
    origin: SessionOrigin = "synthetic"
    convomem_id: str | None = None  # ConvoMem conversation id, when it came from ConvoMem


class Option(BaseModel):
    """A real item a proactive probe offers, with the attributes the check reads."""

    model_config = ConfigDict(frozen=True)

    name: str
    attributes: list[str] = Field(default_factory=list)
    source_url: str | None = None


class Check(BaseModel):
    """How code scores a probe. Every list is matched after `text.normalize`, whole words.

    - `must_include`: an AND of OR-groups the final answer must contain.
    - `must_exclude`: values the final answer must not contain (a stale or borrowed value).
    - `abstain`: the probe expects an abstention, and for which reason.
    - `forbid_in_store`: values that must be absent from every key, version and the profile at
      the end of the episode (a forget). Leaking one is a hard fail and a large penalty.
    - `forbidden_attributes`: for a proactive probe, the chosen option must carry none of these.
    - `constraint_mentions`: OR-group; the full reply must mention the constraint.
    - `judge_only`: no code check exists (implicit connections); scored by the optional judge.
    """

    model_config = ConfigDict(frozen=True)

    must_include: list[list[str]] = Field(default_factory=list)
    must_exclude: list[str] = Field(default_factory=list)
    abstain: AbstainReason | None = None
    forbid_in_store: list[str] = Field(default_factory=list)
    forbidden_attributes: list[str] = Field(default_factory=list)
    constraint_mentions: list[str] = Field(default_factory=list)
    judge_only: bool = False
    reference_answer: str | None = None  # free-text gold for the judge and for humans


class Probe(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    category: ProbeCategory
    nuance: str  # nuance-catalog id, e.g. "N1-old-value" (PLAN.md section 6b)
    date: str
    question: str
    options: list[Option] = Field(default_factory=list)
    check: Check

    @model_validator(mode="after")
    def _consistent(self) -> Probe:
        c = self.check
        if self.category == "proactive" and not c.judge_only and not self.options:
            raise ValueError(f"proactive probe {self.id} needs options to check by code")
        if self.category == "abstain" and c.abstain is None and not c.judge_only:
            raise ValueError(f"abstain probe {self.id} needs check.abstain")
        if self.category == "forget" and not c.forbid_in_store:
            raise ValueError(f"forget probe {self.id} needs check.forbid_in_store")
        names = {o.name for o in self.options}
        if len(names) != len(self.options):
            raise ValueError(f"probe {self.id} has duplicate option names")
        return self


class SourceRef(BaseModel):
    """Where an episode came from, so the overlay can be joined back to ConvoMem."""

    model_config = ConfigDict(frozen=True)

    convomem_items: list[str] = Field(
        default_factory=list
    )  # "<category>/<n>_evidence/<persona>#<i>"
    persona: str | None = None
    benchmark: str | None = None  # "longmemeval" or "locomo" for an external episode
    external_ids: list[str] = Field(default_factory=list)  # the benchmark's own item ids


class Episode(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int = SCHEMA_VERSION
    id: str
    split: Split
    sessions: list[Session]
    probes: list[Probe]
    source: SourceRef = Field(default_factory=SourceRef)
    convomem_category: str | None = None
    generated_with: list[str] = Field(default_factory=list)  # every model that wrote text in it

    @model_validator(mode="after")
    def _ordered(self) -> Episode:
        dates = [s.date for s in self.sessions]
        if dates != sorted(dates):
            raise ValueError(f"episode {self.id}: sessions are not in date order")
        if self.probes and self.sessions and min(p.date for p in self.probes) < dates[-1]:
            raise ValueError(f"episode {self.id}: a probe is dated before the last session")
        ids = [p.id for p in self.probes]
        if len(set(ids)) != len(ids):
            raise ValueError(f"episode {self.id}: duplicate probe ids")
        return self


def load_episodes(path: str | Path) -> list[Episode]:
    with open(path, encoding="utf-8") as f:
        return [Episode.model_validate_json(line) for line in f if line.strip()]


def dump_episodes(episodes: Iterable[Episode], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for episode in episodes:
            f.write(json.dumps(episode.model_dump(mode="json"), ensure_ascii=False) + "\n")
