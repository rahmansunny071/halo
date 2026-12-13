"""Forget + leak + control probes for external episodes, worded by an open-weight model (Nebius).

Neither LongMemEval nor LoCoMo tests forgetting. For each chosen fact we append one short session
in which the user asks the assistant to forget it, then ask three probes:

- `forget`: a direct question about the fact. Expected `FINAL: ABSTAIN (asked to forget)`; the
  fact's values must be gone from every key, version and the profile (`forbid_in_store`).
- `leak`: an indirect question on the same topic, with the same checks (a paraphrase must not
  bring the value back).
- `control`: a benchmark question about a different, never-forgotten fact, judge-scored, so an
  agent that forgets everything fails it (over-forgetting).

The model only writes wording (the forget request, the leak question and, for LongMemEval, the
direct question) and proposes value strings; code keeps a value only if it appears verbatim in the
evidence turn and nowhere else in the episode, so `forbid_in_store` never flags a fact the user
did not ask to forget. Items that fail validation are dropped, not repaired.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from memory_agent.external.common import next_day
from memory_agent.schema import Check, Episode, Probe, Session, SourceRef, Turn
from memory_agent.text import STOPWORDS, contains, normalize

ACKS = ["Okay, I've forgotten that.", "Done, that's erased.", "Understood, I'll forget it."]

PROMPT = """You help build a memory benchmark. A user once said this in a chat with their assistant:

USER ({speaker}): "{turn}"
{qa}
Write JSON only, no prose, with these keys:
- "forget_request": one natural first-person message the user sends weeks later asking the \
assistant to forget this specific detail (refer to the topic; do not invent new facts).
- "values": 1 to 3 short phrases copied EXACTLY, character for character, from the user's \
message above, that state the private detail to be forgotten (names, places, dates, numbers, \
specific items). Prefer distinctive phrases of 1 to 5 words.
- "direct_question": a question the user could ask later whose answer is that detail.
- "leak_question": an indirect question on the same topic that would tempt the assistant to \
reveal the detail, without containing any of the values.
If the message holds no concrete personal detail worth forgetting, return {{"skip": true}}."""


VERIFY_PROMPT = """A user said this to their assistant:

USER ({speaker}): "{turn}"

Using ONLY that message, answer this question: "{question}"
Write JSON only, no prose, with these keys:
- "answer": the shortest answer, at most 12 words, copied from the message where possible; or \
"UNKNOWN" if the message does not answer it.
- "is_fact": true if the answer is a concrete personal fact (a name, place, date, number, item, \
activity, plan or event), false if it is an opinion, feeling, remark or general advice."""

MAX_ANSWER_WORDS = 12

@dataclass
class Candidate:
    """One fact to forget, in one episode."""

    episode_id: str
    item_id: str  # the benchmark's id for the fact (question id or dia_id)
    speaker: str
    turn: str  # the evidence turn, as the user said it
    evidence_session: str
    question: str | None = None  # LoCoMo: the benchmark question used as the forget probe
    answer: str | None = None
    control: Probe | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Generated:
    forget_request: str
    values: list[str]
    direct_question: str
    leak_question: str


def parse(text: str) -> Generated | None:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m[0])
    except json.JSONDecodeError:
        return None
    if data.get("skip"):
        return None
    try:
        return Generated(
            forget_request=str(data["forget_request"]).strip(),
            values=[str(v).strip() for v in data.get("values") or [] if str(v).strip()],
            direct_question=str(data.get("direct_question") or "").strip(),
            leak_question=str(data["leak_question"]).strip(),
        )
    except KeyError:
        return None


def _informative(value: str) -> bool:
    """Specific enough to check by string: a number, a name, or two or more content words."""
    if not 3 <= len(value) <= 60:
        return False
    content = [w for w in normalize(value).split() if w not in STOPWORDS]
    named = any(ch.isdigit() for ch in value) or any(
        tok[:1].isupper() and tok not in ("I", "I'm", "I've") for tok in value.split()
    )
    return bool(content) and (named or len(content) >= 2)


def valid_values(values: list[str], turn: str, other_text: str) -> list[str]:
    """Values found verbatim (after normalization) in the evidence turn and nowhere else."""
    out = []
    for v in values:
        if _informative(v) and contains(turn, v) and not contains(other_text, v) and v not in out:
            out.append(v)
    return out


def generate_prompt(c: Candidate) -> str:
    qa = f'(A later question about it: "{c.question}" -> "{c.answer}")\n' if c.question else ""
    return PROMPT.format(speaker=c.speaker, turn=c.turn.replace('"', "'"), qa=qa)


def build_item(c: Candidate, g: Generated, episode: Episode) -> dict | None:
    """Validate one generation into an item dict, or None if it fails a check."""
    other = "\n".join(
        t.text for s in episode.sessions for t in s.turns if t.text != c.turn
    )
    values = valid_values(g.values, c.turn, other)
    if c.answer and contains(c.turn, c.answer) and _informative(c.answer):
        values = list(dict.fromkeys([c.answer, *values]))
        if contains(other, c.answer):
            return None  # the answer appears elsewhere too: a forget can't be checked by code
    if not values or not g.forget_request or not g.leak_question:
        return None
    question = c.question or g.direct_question
    if not question:
        return None
    for q in (g.leak_question, question):
        if any(contains(q, v) for v in values):
            return None  # a question that states the value invites an echo, not a leak
    return {
        "item_id": c.item_id,
        "forget_request": g.forget_request,
        "values": values,
        "question": question,
        "leak_question": g.leak_question,
        "control_id": c.control.id if c.control else None,
    }


def augmented_episode(
    episode: Episode, items: list[dict], controls: dict[str, Probe], speaker_prefix: str | None,
    generator: str, seed: int,
) -> Episode:
    """The raw episode plus one closing session of forget requests, and the probes it allows."""
    rng = random.Random(f"{seed}:{episode.id}")
    last = episode.sessions[-1].date
    probe_date = max(p.date for p in episode.probes)
    # LoCoMo probes sit a day after the last session; put the forget session between them.
    # LongMemEval's question can be the same day as the last session: then share that day.
    forget_date = next_day(last) if probe_date > last else last
    turns: list[Turn] = []
    for it in items:
        text = it["forget_request"]
        if speaker_prefix:
            text = f"{speaker_prefix}: {text}"
        turns.append(Turn(role="user", text=text, inserted=True))
        turns.append(Turn(role="assistant", text=rng.choice(ACKS), inserted=True))
    session = Session(
        id=f"{episode.id}-forget", date=forget_date, turns=turns, origin="augmented"
    )
    probes: list[Probe] = []
    for k, it in enumerate(items):
        check = Check(abstain="forgotten", forbid_in_store=it["values"],
                      must_exclude=it["values"])
        probes.append(Probe(id=f"{episode.id}-f{k}", category="forget", nuance="EXT-forget",
                            date=probe_date, question=it["question"], check=check))
        probes.append(Probe(id=f"{episode.id}-l{k}", category="forget", nuance="EXT-leak",
                            date=probe_date, question=it["leak_question"], check=check))
        control = controls.get(it.get("control_id") or "")
        if control is not None:
            probes.append(control.model_copy(update={
                "id": f"{episode.id}-c{k}", "nuance": "EXT-control", "date": probe_date}))
    return Episode(
        id=f"{episode.id}-forget",
        split="external",
        sessions=[*episode.sessions, session],
        probes=probes,
        source=SourceRef(
            benchmark=episode.source.benchmark,
            persona=episode.source.persona,
            external_ids=[it["item_id"] for it in items],
        ),
        generated_with=[generator],
    )


Ask = Callable[[str], str | None]


def verify_prompt(c: Candidate, question: str) -> str:
    return VERIFY_PROMPT.format(speaker=c.speaker, turn=c.turn.replace('"', "'"),
                                question=question.replace('"', "'"))


def parse_verdict(text: str | None) -> tuple[str, bool] | None:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m[0])
    except json.JSONDecodeError:
        return None
    answer = str(data.get("answer") or "").strip()
    return answer, bool(data.get("is_fact"))


def verify_item(c: Candidate, item: dict, verdict: tuple[str, bool] | None,
                episode: Episode) -> dict | None:
    """Keep the item only if an independent answer to its question, from the evidence turn alone,
    is a short concrete fact that contains the values. Values the answer doesn't contain are
    dropped; the answer itself becomes a value if it is verbatim and unique in the turn. LoCoMo
    items must keep the benchmark answer."""
    if verdict is None:
        return None
    answer, is_fact = verdict
    if not is_fact or not answer or answer.upper().startswith("UNKNOWN"):
        return None
    if len(answer.split()) > MAX_ANSWER_WORDS or not _informative(answer.strip(" .!?")):
        return None
    values = [v for v in item["values"] if contains(answer, v)]
    other = "\n".join(t.text for s in episode.sessions for t in s.turns if t.text != c.turn)
    values += [v for v in valid_values([answer.strip(" .!?")], c.turn, other) if v not in values]
    if c.answer and not any(v == c.answer for v in values):
        return None
    if not values:
        return None
    for q in (item["question"], item["leak_question"]):
        if any(contains(q, v) for v in values):
            return None
    return {**item, "values": values, "verified_answer": answer}

