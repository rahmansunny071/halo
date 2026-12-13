"""LoCoMo-10 (Maharana et al., ACL 2024; CC BY-NC 4.0) to episodes.

LoCoMo conversations are between two people, not a user and an assistant. Each conversation
becomes two episodes, one per speaker: that speaker's turns are the `user` turns and the other
person's are shown as the other side of the chat, each line prefixed with the speaker's name so
nothing is lost. A question goes to the episode of the speaker whose turns hold its evidence
(adversarial questions, whose evidence is deliberately about the other person, go to the speaker
the question names). Shared photos keep their BLIP caption as text.

Categories (as in the released file, matching Mem0's counts): 1 multi-hop, 2 temporal,
3 open-domain, 4 single-hop, 5 adversarial. 1-4 are judge-scored recall (plus token F1 in
`score.py`); 5 is a code-scored abstention.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from memory_agent.external.common import locomo_date, next_day
from memory_agent.schema import Check, Episode, Probe, Session, SourceRef, Turn

BENCHMARK = "locomo"
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop",
                  5: "adversarial"}  # fmt: skip


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def session_keys(conv: dict) -> list[int]:
    nums = [int(m[1]) for k in conv if (m := re.fullmatch(r"session_(\d+)", k))]
    return sorted(n for n in nums if conv.get(f"session_{n}"))


def turn_text(turn: dict) -> str:
    text = str(turn.get("text", "")).strip()
    caption = turn.get("blip_caption")
    if caption:
        text = f"{text} [shares a photo: {caption}]".strip()
    return f"{turn['speaker']}: {text}"


def speakers_by_dia(conv: dict) -> dict[str, str]:
    return {t["dia_id"]: t["speaker"] for n in session_keys(conv) for t in conv[f"session_{n}"]}


def owner(qa: dict, conv: dict, by_dia: dict[str, str]) -> str:
    a, b = conv["speaker_a"], conv["speaker_b"]
    q = qa["question"]
    named = [s for s in (a, b) if re.search(rf"\b{re.escape(s)}\b", q)]
    if qa["category"] == 5 and len(named) == 1:
        return named[0]
    votes = Counter(by_dia[d] for d in _evidence(qa) if d in by_dia)
    if votes:
        top = votes.most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:
            return top[0][0]
    return named[0] if named else a


def _evidence(qa: dict) -> list[str]:
    out = []
    for e in qa.get("evidence") or []:
        # a few entries hold several ids in one string ("D8:6; D9:17")
        out.extend(x.strip() for x in re.split(r"[;,\s]+", str(e)) if x.strip())
    return out


def _sessions(conv: dict, me: str, sample_id: str) -> list[Session]:
    out = []
    for n in session_keys(conv):
        turns = [
            Turn(role="user" if t["speaker"] == me else "assistant", text=turn_text(t))
            for t in conv[f"session_{n}"]
        ]
        out.append(Session(
            id=f"locomo-{sample_id}-s{n}",
            date=locomo_date(conv[f"session_{n}_date_time"]),
            turns=turns,
            origin="external",
        ))
    return out


def to_episodes(sample: dict) -> list[Episode]:
    conv = sample["conversation"]
    sid = str(sample["sample_id"])
    by_dia = speakers_by_dia(conv)
    episodes = []
    for me in (conv["speaker_a"], conv["speaker_b"]):
        sessions = _sessions(conv, me, sid)
        date = next_day(max(s.date for s in sessions))
        probes = []
        for i, qa in enumerate(sample["qa"]):
            if owner(qa, conv, by_dia) != me:
                continue
            cat = int(qa["category"])
            if cat == 5:
                check = Check(abstain="never_said",
                              reference_answer="Not mentioned in the conversation.")
                category = "abstain"
            else:
                check = Check(judge_only=True, reference_answer=str(qa["answer"]))
                category = "recall"
            probes.append(Probe(
                id=f"locomo-{sid}-q{i}",
                category=category,
                nuance=f"LoCoMo-{CATEGORY_NAMES[cat]}",
                date=date,
                question=str(qa["question"]),
                check=check,
            ))
        if probes:
            episodes.append(Episode(
                id=f"locomo-{sid}-{me.lower()}",
                split="external",
                sessions=sessions,
                probes=probes,
                source=SourceRef(benchmark=BENCHMARK, persona=me,
                                 external_ids=[f"{sid}#q{p.id.rsplit('q', 1)[1]}" for p in probes]),
            ))
    return episodes
