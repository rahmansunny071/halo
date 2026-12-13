"""ConvoMem access for the data lane: item ids, the three-way persona split, and episode building.

Reads ConvoMem through convomem-arena's loader (`convomem_arena.data`, used read-only). Nothing
here writes ConvoMem text to disk: selection keeps ids only, and `build_episode` joins ids back to
the text at use time.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from convomem_arena.data import (
    CATEGORIES,
    EVIDENCE_ROOT,
    FILLER_ROOT,
    Conversation,
    EvidenceItem,
    HubSource,
    Source,
    parse_evidence_file,
    parse_filler_file,
    persona_split,
)

from memory_agent.schema import Check, Probe, Session, Turn

# Persona files held out of train in every build (ids only), so the published split reproduces.
PINNED_PERSONAS = {
    "dev": frozenset(
        {
            "03d6ce14-747d-43cb-8b31-d9c73391f58c_Technical_Support_Engineer_Tier_1.json",
            "06f8095e-9b97-4230-bf08-2b75ef6b0708_Data_Quality_Steward.json",
            "0b4fb858-701e-4b33-972f-170cc36ffd12_Partner_Success_Manager.json",
            "0ca7f1fa-ba51-4f86-9c09-21a6ff295db2_Onboarding_Specialist_Support.json",
            "13c67407-8805-4283-8f1e-9707c0ae289c_Technical_Account_Manager_TAM.json",
            "13f89975-b741-47b1-885c-f6e811ff91c5_Regional_Sales_Director.json",
        }
    ),
    "test": frozenset(
        {
            "0050e213-5032-42a0-8041-b5eef2f8ab91_Telemarketer.json",
            "26dfecae-3263-42be-9ed1-4d520830dd0b_Internal_Auditor.json",
            "278c493a-a393-42ad-97bf-d048bb6e4456_Solutions_Engineer__Presales_Consultant.json",
            "35b7843a-b12e-433b-8a9e-84e4374648aa_Chief_Revenue_Officer_CRO.json",
            "4a74631c-3ac2-457e-8405-6150fa7a5281_Business_Analyst.json",
            "55031d4d-fdf6-4587-b77f-b40fc4e4d097_Renewals_Manager.json",
        }
    ),
}
SHORT_ANSWER_WORDS = 3  # a gold answer this short is matched by code; longer ones need a key span


@dataclass(frozen=True)
class ItemRef:
    """One ConvoMem evidence item: `<category>/<n>_evidence/<persona_file>#<index>`."""

    category: str
    evidence_count: int
    persona_file: str
    index: int

    @property
    def id(self) -> str:
        return f"{self.category}/{self.evidence_count}_evidence/{self.persona_file}#{self.index}"

    @classmethod
    def parse(cls, item_id: str) -> ItemRef:
        path, index = item_id.rsplit("#", 1)
        category, folder, persona_file = path.split("/", 2)
        return cls(category, int(folder.split("_", 1)[0]), persona_file, int(index))

    @classmethod
    def of(cls, item: EvidenceItem) -> ItemRef:
        return cls(item.category, item.evidence_count, item.persona_file, item.item_index)


def persona_name(persona_file: str) -> str:
    return persona_file.removesuffix(".json")


def assign_split(persona_file: str, seed: int) -> str:
    """The split of a persona, the same in every process.

    - The `PINNED_PERSONAS` are always in our `dev` and `test`.
    - Every other convomem-arena `dev` persona (`persona_split`) is `train`.
    - Every other convomem-arena `test` persona is halved by a seeded hash into `test` and the
      untouched `benchmark` slice; none ever reaches training.
    """
    if persona_file in PINNED_PERSONAS["dev"]:
        return "dev"
    if persona_file in PINNED_PERSONAS["test"]:
        return "test"
    if persona_split(persona_file) == "dev":
        return "train"
    digest = hashlib.sha256(f"{seed}:{persona_name(persona_file)}".encode()).digest()
    return "test" if int.from_bytes(digest[:8], "big") / 2**64 < 0.5 else "benchmark"


class ConvoMemReader:
    """Item and filler lookups over a convomem-arena `Source` (Hub by default, cached)."""

    def __init__(self, source: Source | None = None) -> None:
        self.source = source or HubSource()
        self._file = lru_cache(maxsize=64)(self._read_items)
        self.filler = lru_cache(maxsize=64)(self._read_filler)

    def folder(self, category: str, evidence_count: int) -> str:
        return f"{EVIDENCE_ROOT}/{CATEGORIES[category][0]}/{evidence_count}_evidence"

    def persona_files(self, category: str, evidence_count: int) -> list[str]:
        return self.source.list_files(self.folder(category, evidence_count))

    def items(self, category: str, evidence_count: int, persona_file: str) -> list[EvidenceItem]:
        return self._file(category, evidence_count, persona_file)

    def iter_items(self, category: str) -> Iterator[EvidenceItem]:
        for n in CATEGORIES[category][1]:
            for persona_file in self.persona_files(category, n):
                yield from self.items(category, n, persona_file)

    def item(self, ref: ItemRef) -> EvidenceItem:
        for item in self.items(ref.category, ref.evidence_count, ref.persona_file):
            if item.item_index == ref.index:
                return item
        raise KeyError(f"no ConvoMem item {ref.id}")

    def filler_by_id(self, persona_file: str) -> dict[str, Conversation]:
        return {c.id: c for c in self.filler(persona_file)}

    def _read_items(self, category: str, n: int, persona_file: str) -> list[EvidenceItem]:
        payload = self.source.read_json(f"{self.folder(category, n)}/{persona_file}")
        return parse_evidence_file(payload, category, n, persona_file)

    def _read_filler(self, persona_file: str) -> list[Conversation]:
        return parse_filler_file(self.source.read_json(f"{FILLER_ROOT}/{persona_file}"))


def to_session(
    conversation: Conversation, session_id: str, date: str, origin: str, max_messages: int | None
) -> Session:
    messages = conversation.messages[:max_messages] if max_messages else conversation.messages
    turns = [
        Turn(role="user" if m.speaker == "User" else "assistant", text=m.text)
        for m in messages
        if m.speaker in ("User", "Assistant")
    ]
    return Session(
        id=session_id, date=date, turns=turns, origin=origin, convomem_id=conversation.id
    )


def convomem_probe(item: EvidenceItem, probe_id: str, date: str) -> Probe:
    """The item's own question as a probe."""
    return probe_for(item.category, item.question, item.answer, probe_id, date)


def probe_for(category: str, question: str, answer: str, probe_id: str, date: str) -> Probe:
    """A ConvoMem question as a probe, checked by code where ConvoMem's gold allows it."""
    answer = answer.strip()
    if category == "abstention":
        return Probe(
            id=probe_id,
            category="abstain",
            nuance="CM-abstention",
            date=date,
            question=question,
            check=Check(abstain="never_said", reference_answer=answer),
        )
    probe_category = {
        "user_facts": "recall",
        "assistant_facts": "recall",
        "changing_facts": "update",
        "preferences": "proactive",
        "implicit_connections": "recall",
    }[category]
    short = len(answer.split()) <= SHORT_ANSWER_WORDS and category in (
        "user_facts",
        "assistant_facts",
        "changing_facts",
    )
    check = (
        Check(must_include=[[answer.rstrip(".")]], reference_answer=answer)
        if short
        else Check(judge_only=True, reference_answer=answer)
    )
    return Probe(
        id=probe_id,
        category=probe_category,
        nuance=f"CM-{category}",
        date=date,
        question=question,
        check=check,
    )
