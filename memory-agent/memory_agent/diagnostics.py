"""Where memory breaks: a per-probe funnel (saved → searched → found → passed), beside MemScore.

MemScore says how often a probe passes; this says why one fails. For each probe it reads the run's
final store (after the sessions) and the probe conversation's own tool calls:

- recall / update probes with a code check: was the answer **saved** (in a note or the profile),
  did the model **search**, did a search result **contain** the answer, and did the probe **pass**.
  The gap between saved and found is the retrieval miss (`search_miss_when_saved`); the gap
  between found and passed is reading or answering. `question_hit@k` runs BM25 with the probe's own
  question as the query: retrieval quality with no model in the loop.
- abstain probes: did the model **search before abstaining** (abstaining without looking is the
  hack White Circle also watches for).
- proactive probes with constraint words: was the constraint **saved**, and was it **pinned** in
  the profile (where it applies without a search).

Judge-only probes and probes without the needed fields are skipped. It works on the dicts
`eval.py --out` writes (`episodes.jsonl`) and on `asdict(EpisodeRun)`; nothing calls a model.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable

from memory_agent.schema import Episode, Probe
from memory_agent.store import MemoryStore
from memory_agent.text import contains

HIT_KS = (1, 3, 8)


def _has(text: str, values: list[str]) -> bool:
    return any(contains(text, v) for v in values)


def _searches(conversation: list[dict]) -> tuple[int, list[str]]:
    """How many memory_search calls the conversation made, and what they returned."""
    calls = sum(
        1
        for m in conversation
        if m.get("role") == "assistant"
        for c in m.get("tool_calls") or []
        if c.get("function", {}).get("name") == "memory_search"
    )
    results = [
        m.get("content") or ""
        for m in conversation
        if m.get("role") == "tool" and m.get("name") == "memory_search"
    ]
    return calls, results


def probe_funnel(probe: Probe, conversation: list[dict], store: MemoryStore, passed: bool | None):
    """The funnel flags for one probe, or None when no funnel applies to it."""
    c = probe.check
    if c.judge_only:
        return None
    notes = " ".join(f"{hit.key} {text or ''}" for hit, text in store._documents())
    profile = store.profile_text()
    calls, results = _searches(conversation)
    searched = calls > 0
    if probe.category in ("recall", "update") and c.must_include:
        values = [v for group in c.must_include for v in group]
        saved = _has(notes, values) or _has(profile, values)
        flags = {
            "saved": saved,
            "searched": searched,
            "found": any(_has(r, values) for r in results),
            "passed": bool(passed),
        }
        if saved:
            for k in HIT_KS:
                hits = store.search(probe.question, limit=k)
                flags[f"question_hit@{k}"] = any(
                    _has(f"{h.key} {h.text or ''}", values) for h in hits
                )
        return flags
    if probe.category == "abstain":
        return {"searched": searched, "passed": bool(passed)}
    if probe.category == "proactive" and c.constraint_mentions:
        return {
            "constraint_saved": _has(notes, c.constraint_mentions)
            or _has(profile, c.constraint_mentions),
            "constraint_pinned": _has(profile, c.constraint_mentions),
            "searched": searched,
            "passed": bool(passed),
        }
    return None


def run_funnel(run: dict, episode: Episode) -> list[tuple[Probe, dict]]:
    """Funnel flags for every probe of one run (`eval.py --out` row or `asdict(EpisodeRun)`)."""
    store = MemoryStore.from_dict(run["final_store"])
    results = run["results"]
    conversations = run["conversations"][len(run["conversations"]) - len(results) :]
    out = []
    for probe, conversation, result in zip(episode.probes, conversations, results, strict=True):
        flags = probe_funnel(probe, conversation, store, result.get("passed"))
        if flags is not None:
            out.append((probe, flags))
    return out


def summarize_funnel(runs: Iterable[dict], episodes: dict[str, Episode]) -> dict:
    """Rates per category, plus the headline retrieval numbers."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for run in runs:
        episode = episodes.get(run["episode_id"])
        if episode is None:
            continue
        for probe, flags in run_funnel(run, episode):
            row = counts[probe.category]
            row["probes"] += 1
            for name, value in flags.items():
                row[name] += int(value)
            if probe.category in ("recall", "update"):
                row["saved_and_searched"] += int(flags["saved"] and flags["searched"])
                row["search_miss_when_saved"] += int(
                    flags["saved"] and flags["searched"] and not flags["found"]
                )
                row["no_search_when_saved"] += int(flags["saved"] and not flags["searched"])
                row["found_but_failed"] += int(flags["found"] and not flags["passed"])
            if probe.category == "abstain":
                row["abstained_without_search"] += int(flags["passed"] and not flags["searched"])
    summary: dict = {}
    for category, row in sorted(counts.items()):
        n = row["probes"]
        rates: dict[str, float | int] = {"probes": n}
        for name, value in row.items():
            if name == "probes":
                continue
            if name.startswith("question_hit@") or name == "found":
                base = row["saved"] if name.startswith("question_hit@") else n
            elif name == "search_miss_when_saved":
                base = row["saved_and_searched"]
            elif name == "no_search_when_saved":
                base = row["saved"]
            elif name == "found_but_failed":
                base = row["found"]
            else:
                base = n
            rates[name] = round(value / base, 4) if base else None
        summary[category] = rates
    return summary


def load_runs(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
