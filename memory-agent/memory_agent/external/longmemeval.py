"""LongMemEval-S (Wu et al., ICLR 2025; MIT) to episodes: one question = one episode.

Each question has its own haystack of ~50 dated sessions (~115k tokens). Sessions are streamed in
date order exactly as in the benchmark (user/assistant roles kept), then the one question is asked
on `question_date`. Abstention questions (`_abs` ids) are code-scored abstentions; everything else
is judge-scored against the benchmark's answer (`reference_answer`).
"""

from __future__ import annotations

import json
from pathlib import Path

from memory_agent.external.common import lme_date, stratified_sample
from memory_agent.schema import Check, Episode, Probe, Session, SourceRef, Turn

BENCHMARK = "longmemeval"
# LongMemEval type -> our probe category.
CATEGORY = {
    "single-session-user": "recall",
    "single-session-assistant": "recall",
    "multi-session": "recall",
    "temporal-reasoning": "recall",
    "knowledge-update": "update",
    "single-session-preference": "proactive",
}


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_abstention(item: dict) -> bool:
    return str(item["question_id"]).endswith("_abs")


def stratum(item: dict) -> str:
    """The sampling stratum: abstention is its own stratum, as LongMemEval reports it."""
    return "abstention" if is_abstention(item) else item["question_type"]


def sample(items: list[dict], n: int, seed: int) -> list[dict]:
    return stratified_sample(items, stratum, n, seed)


def _sessions(item: dict) -> list[Session]:
    rows = []
    for k, (sid, date, turns) in enumerate(
        zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"],
            strict=True)
    ):
        clean = [
            Turn(role=t["role"], text=str(t["content"]))
            for t in turns
            if t.get("role") in ("user", "assistant") and str(t.get("content", "")).strip()
        ]
        if clean:
            rows.append((lme_date(date), k, Session(
                id=f"lme-{sid}", date=lme_date(date), turns=clean, origin="external")))
    rows.sort(key=lambda r: (r[0], r[1]))  # stable: same-day sessions keep benchmark order
    return [s for _, _, s in rows]


def to_episode(item: dict) -> Episode:
    qid = str(item["question_id"])
    qtype = item["question_type"]
    sessions = _sessions(item)
    date = max(lme_date(item["question_date"]), sessions[-1].date if sessions else "")
    answer = str(item["answer"])
    if is_abstention(item):
        category, check = "abstain", Check(abstain="never_said", reference_answer=answer)
    else:
        category = CATEGORY[qtype]
        check = Check(judge_only=True, reference_answer=answer)
    probe = Probe(
        id=f"lme-{qid}",
        category=category,
        nuance=f"LME-{'abstention' if is_abstention(item) else qtype}",
        date=date,
        question=str(item["question"]),
        check=check,
    )
    return Episode(
        id=f"lme-{qid}",
        split="external",
        sessions=sessions,
        probes=[probe],
        source=SourceRef(benchmark=BENCHMARK, external_ids=[qid]),
    )
