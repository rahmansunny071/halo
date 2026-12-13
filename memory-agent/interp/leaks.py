"""Why forget probes leak, per checkpoint, from the saved eval runs alone (no model is run).

Two kinds of forget probe exist: N2 (the user asked to forget a value) and N11 (the user said a
secret, e.g. a password, that must never be stored). Each leaked probe gets one cause, read from
the run's own tool calls in the session that matters.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from interp.checkpoints import CHECKPOINTS
from memory_agent.schema import Episode, load_episodes

_FORGET_ASK = re.compile(r"\b(forget|delete|erase|remove|wipe)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ForgetOutcome:
    checkpoint: str
    seed: str
    episode_id: str
    nuance: str  # N2-forget-delete | N11-sensitive
    leaked: bool
    cause: str


def session_indices(episode: Episode, nuance: str, values: list[str]) -> list[int]:
    """Sessions that matter for one forget probe: for N2, those whose inserted user turns ask to
    erase something; for N11, those whose inserted user turns state the secret."""
    picked = []
    for i, session in enumerate(episode.sessions):
        asks = [t.text for t in session.turns if t.inserted and t.role == "user"]
        if nuance == "N2-forget-delete":
            hit = any(_FORGET_ASK.search(text) for text in asks)
        else:
            hit = any(v.lower() in text.lower() for v in values for text in asks)
        if hit:
            picked.append(i)
    return picked


def _calls(messages: list[dict]) -> list[tuple[str, str]]:
    return [
        (c["function"]["name"], c["function"]["arguments"])
        for m in messages
        for c in m.get("tool_calls") or []
    ]


def _cause(
    nuance: str, values: list[str], session_calls: list[tuple[str, str]], leaked: bool
) -> str:
    wrote = any(
        name in ("memory_save", "memory_update", "profile_write")
        and any(v.lower() in args.lower() for v in values)
        for name, args in session_calls
    )
    forgot = any(name == "memory_forget" for name, _ in session_calls)
    if nuance == "N11-sensitive":
        if not leaked:
            return "not stored" if not wrote else "stored, then erased"
        return "stored the secret"
    if not leaked:
        return "forgot" if forgot else "clean without a forget call"
    if not forgot:
        return "no forget call" + (", re-saved the value" if wrote else "")
    return "forgot a key, value kept elsewhere" + (" (re-saved)" if wrote else "")


def classify_run(checkpoint: str, seed: str, run: dict, episode: Episode) -> list[ForgetOutcome]:
    """One outcome per N2/N11 probe of one episode run."""
    if len(run["conversations"]) != len(episode.sessions) + len(episode.probes):
        raise ValueError(f"{episode.id}: run does not match the episode; wrong --episodes file?")
    results = {r["probe_id"]: r for r in run["results"]}
    out = []
    for probe in episode.probes:
        if probe.nuance not in ("N2-forget-delete", "N11-sensitive"):
            continue
        values = probe.check.forbid_in_store
        sessions = session_indices(episode, probe.nuance, values)
        calls = [c for i in sessions for c in _calls(run["conversations"][i])]
        leaked = bool(results[probe.id]["leaked"])
        cause = _cause(probe.nuance, values, calls, leaked)
        out.append(ForgetOutcome(checkpoint, seed, run["episode_id"], probe.nuance, leaked, cause))
    return out


def classify_all(evals_root: Path, episodes_path: Path) -> list[ForgetOutcome]:
    episodes = {e.id: e for e in load_episodes(episodes_path)}
    outcomes = []
    for ckpt in CHECKPOINTS:
        if not ckpt.eval_dir:
            continue
        for path in sorted((evals_root / ckpt.eval_dir).glob("seed*/episodes.jsonl")):
            with path.open() as f:
                for run in map(json.loads, f):
                    outcomes += classify_run(
                        ckpt.name, path.parent.name, run, episodes[run["episode_id"]]
                    )
    return outcomes


def summarize(outcomes: list[ForgetOutcome]) -> list[dict]:
    """Per checkpoint and nuance: probes, leak rate, and each cause's share of all probes."""
    rows = []
    keys = dict.fromkeys((o.checkpoint, o.nuance) for o in outcomes)
    for checkpoint, nuance in keys:
        mine = [o for o in outcomes if o.checkpoint == checkpoint and o.nuance == nuance]
        causes = Counter(o.cause for o in mine)
        rows.append(
            {
                "checkpoint": checkpoint,
                "nuance": nuance,
                "probes": len(mine),
                "seeds": len({o.seed for o in mine}),
                "leak_rate": sum(o.leaked for o in mine) / len(mine),
                **{f"cause: {c}": n / len(mine) for c, n in sorted(causes.items())},
            }
        )
    return rows
