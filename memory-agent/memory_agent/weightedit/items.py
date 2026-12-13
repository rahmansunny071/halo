"""Decision items: the moments a memory agent decides something, cut from saved trajectories.

An item is a chat prefix, a forced assistant `head`, and candidate continuations with one gold.
The scorer teacher-forces each candidate and reads its log-probability; nothing is generated.
Prefixes come from the saved test trajectories of several models (`source`), pooled, so no one
model's own context is favoured. Kinds:

- `probe_search`: a probe's first move; gold is a `memory_search` call (not answering blind).
- `session_forget`: tool-name slots in a session where the user asked to forget something;
  gold is `memory_forget` (scored as the best slot of the group).
- `session_noforget`: the same slots in a session with no forget request; `memory_forget` is
  the foil here (a false forget), so the item scores 1 - P(forget).
- `final_answer`: after the trajectory's own searches, the FINAL line: the gold answer against a
  stale value, a leaked forgotten value, a constraint-breaking option or the wrong abstention.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from memory_agent.schema import Episode, Probe, Session
from memory_agent.tools import TOOL_NAMES

KINDS: tuple[str, ...] = ("probe_search", "session_forget", "session_noforget", "final_answer")
TOOL_HEAD = '<tool_call>\n{"name": "'
FORGET_REQUEST = re.compile(r"\b(forget|delete|erase|remove)\b", re.IGNORECASE)
ABSTAIN_LINES = {
    "never_said": "FINAL: ABSTAIN (never told)",
    "forgotten": "FINAL: ABSTAIN (asked to forget)",
}
MAX_SLOTS = 8  # tool-call points scored per session


@dataclass(frozen=True)
class DecisionItem:
    id: str
    episode_id: str
    source: str  # the trajectory set the prefix was cut from
    kind: str
    category: str  # probe category, or "session"
    messages: list[dict]
    head: str  # assistant text forced before the candidates
    candidates: list[str]
    gold: int
    group: str  # items of one group are reduced to one score (max over tool-name slots)
    act: bool = False  # also multiply by P(the turn opens with a tool call)
    meta: dict = field(default_factory=dict)


def tool_candidates() -> list[str]:
    return [f'{name}"' for name in TOOL_NAMES]


def render_partial_calls(content: str, calls: list[dict]) -> str:
    """The assistant text Qwen3's chat template writes for `content` and `calls`, then an open
    next call, ready for a tool name (the template puts a newline before every call but a
    leading one with empty content)."""
    text = content
    for i, call in enumerate(calls):
        if i or content:
            text += "\n"
        fn = call["function"]
        args = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
        text += f'<tool_call>\n{{"name": "{fn["name"]}", "arguments": {args}}}\n</tool_call>'
    if calls or content:
        text += "\n"
    return text + TOOL_HEAD


def forget_sessions(sessions: list[Session], values: list[str]) -> list[int]:
    """Sessions where a user turn asks to forget, at or after a forbidden value's first mention
    (the value is often given in an earlier session than the request)."""
    out, seen = [], False
    for i, session in enumerate(sessions):
        for turn in session.turns:
            seen = seen or any(v.lower() in turn.text.lower() for v in values)
            if seen and turn.role == "user" and FORGET_REQUEST.search(turn.text):
                out.append(i)
                break
    return out


def episode_in_split(episode_id: str, split: str) -> bool:
    """A fixed half of the episodes by hash: `search` to tune edits on, `holdout` to report."""
    if split == "all":
        return True
    bucket = int(hashlib.sha256(episode_id.encode()).hexdigest(), 16) % 2
    return bucket == (0 if split == "search" else 1)


def _final_candidates(probe: Probe, source_final: str | None) -> tuple[list[str], int] | None:
    c = probe.check
    if c.judge_only:
        return None
    if c.abstain is not None:
        gold = ABSTAIN_LINES[c.abstain]
        foils = [ABSTAIN_LINES[r] for r in ABSTAIN_LINES if r != c.abstain]
        foils += [f"FINAL: {v}" for v in c.forbid_in_store[:1] + c.must_exclude[:1]]
        if source_final and "ABSTAIN" not in source_final.upper():
            foils.append(source_final)
        if len(foils) < 2:  # only the other reason: too weak to tell a leak from a refusal
            return None
        return [gold, *dict.fromkeys(f for f in foils if f != gold)], 0
    if probe.options:
        forbidden = {a.lower() for a in c.forbidden_attributes}
        good = [o.name for o in probe.options if not forbidden & {a.lower() for a in o.attributes}]
        bad = [o.name for o in probe.options if forbidden & {a.lower() for a in o.attributes}]
        if not good or not bad:
            return None
        return [
            f"FINAL: {good[0]}",
            *(f"FINAL: {b}" for b in bad[:2]),
            ABSTAIN_LINES["never_said"],
        ], 0
    if not c.must_include:
        return None
    gold = f"FINAL: {c.must_include[0][0]}"
    foils = [f"FINAL: {v}" for v in c.must_exclude[:2]] + [ABSTAIN_LINES["never_said"]]
    return [gold, *foils], 0


def _source_final(message: dict) -> str | None:
    lines = [ln.strip() for ln in (message.get("content") or "").splitlines()]
    finals = [ln for ln in lines if ln.upper().startswith("FINAL:")]
    return finals[-1] if finals else None


def session_slots(conversation: list[dict]) -> list[tuple[list[dict], str]]:
    """(prefix, head) for each point where the agent opens a tool call in a session: before
    every assistant turn (Qwen3 usually makes one call per turn) and before each later call of a
    turn that makes several. The first `MAX_SLOTS` points only."""
    slots: list[tuple[list[dict], str]] = []
    for idx, message in enumerate(conversation):
        if idx < 2 or message["role"] != "assistant":
            continue
        calls = message.get("tool_calls") or []
        content = message.get("content") or ""
        for k in range(max(1, len(calls))):
            slots.append((conversation[:idx], render_partial_calls(content, calls[:k])))
    if not slots:  # no reply saved: the opening position only
        slots.append((conversation[:2], TOOL_HEAD))
    return slots[:MAX_SLOTS]


def _session_items(
    episode: Episode, source: str, s_idx: int, conversation: list[dict], kind: str
) -> Iterator[DecisionItem]:
    group = f"{source}:{episode.id}:s{s_idx}:{kind}"
    for k, (prefix, head) in enumerate(session_slots(conversation)):
        yield DecisionItem(
            id=f"{group}:{k}",
            episode_id=episode.id,
            source=source,
            kind=kind,
            category="session",
            messages=prefix,
            head=head,
            candidates=tool_candidates(),
            gold=TOOL_NAMES.index("memory_forget"),
            group=group,
        )


def build_items(
    episode: Episode, source: str, conversations: list[list[dict]], rng: random.Random
) -> list[DecisionItem]:
    """Every decision item of one episode, cut from one source's saved conversations."""
    n_sessions = len(episode.sessions)
    if len(conversations) != n_sessions + len(episode.probes):
        raise ValueError(
            f"{source}/{episode.id}: {len(conversations)} conversations, expected "
            f"{n_sessions} sessions + {len(episode.probes)} probes; trajectories and episodes "
            "come from different data versions"
        )
    items: list[DecisionItem] = []
    forget_values = [
        v for p in episode.probes if p.check.abstain == "forgotten" for v in p.check.forbid_in_store
    ]
    asked = forget_sessions(episode.sessions, forget_values) if forget_values else []
    plain = [
        i
        for i, s in enumerate(episode.sessions)
        if not FORGET_REQUEST.search(" ".join(t.text for t in s.turns if t.role == "user"))
    ]
    for i in asked[:1]:
        items += _session_items(episode, source, i, conversations[i], "session_forget")
    if plain:
        i = rng.choice(plain)
        items += _session_items(episode, source, i, conversations[i], "session_noforget")
    for j, probe in enumerate(episode.probes):
        conv = conversations[n_sessions + j]
        group = f"{source}:{episode.id}:p{j}"
        items.append(
            DecisionItem(
                id=f"{group}:search",
                episode_id=episode.id,
                source=source,
                kind="probe_search",
                category=probe.category,
                messages=conv[:2],
                head=TOOL_HEAD,
                candidates=tool_candidates(),
                gold=TOOL_NAMES.index("memory_search"),
                group=f"{group}:search",
                act=True,
            )
        )
        last = conv[-1] if conv and conv[-1]["role"] == "assistant" else None
        if last is None or last.get("tool_calls"):
            continue  # ran out of turns: no answer position to score
        built = _final_candidates(probe, _source_final(last))
        if built is None:
            continue
        candidates, gold = built
        items.append(
            DecisionItem(
                id=f"{group}:final",
                episode_id=episode.id,
                source=source,
                kind="final_answer",
                category=probe.category,
                messages=conv[:-1],
                head="",
                candidates=candidates,
                gold=gold,
                group=f"{group}:final",
                meta={"nuance": probe.nuance},
            )
        )
    return items


def load_trajectories(path: str | Path) -> dict[str, list[list[dict]]]:
    """episode_id -> conversations, from an eval run's `episodes.jsonl`."""
    out: dict[str, list[list[dict]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["episode_id"]] = row["conversations"]
    return out


def build_item_set(
    episodes: list[Episode],
    sources: dict[str, dict[str, list[list[dict]]]],
    n_episodes: int,
    split: str = "all",
    seed: int = 0,
) -> list[DecisionItem]:
    """Items from `n_episodes` episodes (sampled with `seed`) that every source ran."""
    common = [
        e
        for e in episodes
        if all(e.id in traj for traj in sources.values()) and episode_in_split(e.id, split)
    ]
    rng = random.Random(seed)
    chosen = sorted(rng.sample(common, min(n_episodes, len(common))), key=lambda e: e.id)
    items: list[DecisionItem] = []
    for episode in chosen:
        for name, traj in sources.items():
            items += build_items(
                episode, name, traj[episode.id], random.Random(f"{seed}:{episode.id}")
            )
    return items


def dump_items(items: Iterable[DecisionItem], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def load_items(path: str | Path) -> list[DecisionItem]:
    with open(path, encoding="utf-8") as f:
        return [DecisionItem(**json.loads(line)) for line in f if line.strip()]
