"""Offline lookup benchmark: replay the models' real `memory_search` queries against saved stores.

A case is one probe of one saved eval run: the post-session store the probe searched, the queries
the model sent, and the probe's gold (`must_include`) and wrong (`must_exclude`) values. Scoring a
`LookupConfig` reruns every query and checks whether the tool's output would have shown the gold
value. No model is called. Rates only; no values from the data are printed.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from memory_agent.lookup import ORIGINAL, LookupConfig, lookup_text, rank
from memory_agent.schema import Episode
from memory_agent.store import MemoryStore
from memory_agent.text import contains, count_tokens, normalize

SCORED = ("recall", "update")
HIT_KS = (1, 3)


@dataclass
class Case:
    source: str
    episode_id: str
    probe_id: str
    category: str
    question: str
    queries: list[str]
    recorded: list[str]
    gold: list[str]
    exclude: list[str]
    store: int  # index into the bench's stores, so a run's store is held once
    gold_saved: bool = False


@dataclass
class Bench:
    stores: list[dict] = field(default_factory=list)
    cases: list[Case] = field(default_factory=list)

    def save(self, path: Path) -> None:
        payload = {"stores": self.stores, "cases": [asdict(c) for c in self.cases]}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Bench:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload["stores"], [Case(**c) for c in payload["cases"]])


def _has(text: str, values: list[str]) -> bool:
    return any(contains(text, v) for v in values)


def _search_calls(conversation: list[dict]) -> tuple[list[str], list[str]]:
    queries = []
    for m in conversation:
        if m.get("role") != "assistant":
            continue
        for call in m.get("tool_calls") or []:
            fn = call.get("function", {})
            if fn.get("name") != "memory_search":
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            queries.append(str((args or {}).get("query", "")))
    outputs = [
        m.get("content") or ""
        for m in conversation
        if m.get("role") == "tool" and m.get("name") == "memory_search"
    ]
    return queries, outputs


def build_bench(runs: Iterable[tuple[str, dict]], episodes: dict[str, Episode]) -> Bench:
    """Cases from `(source label, eval.py episodes.jsonl row)` pairs: recall, update and abstain
    probes with a code check. A probe that never searched keeps an empty query list."""
    bench = Bench()
    for source, run in runs:
        episode = episodes.get(run["episode_id"])
        if episode is None:
            continue
        store_dict = run["final_store"]
        store = MemoryStore.from_dict(store_dict)
        docs = " ".join(f"{h.key} {t or ''}" for h, t in store._documents())
        results = run["results"]
        conversations = run["conversations"][len(run["conversations"]) - len(results) :]
        index = None
        for probe, conversation in zip(episode.probes, conversations, strict=True):
            check = probe.check
            if check.judge_only:
                continue
            if probe.category in SCORED and check.must_include:
                gold = [v for group in check.must_include for v in group]
            elif probe.category == "abstain":
                gold = []
            else:
                continue
            if index is None:
                bench.stores.append(store_dict)
                index = len(bench.stores) - 1
            queries, recorded = _search_calls(conversation)
            bench.cases.append(
                Case(
                    source=source,
                    episode_id=episode.id,
                    probe_id=probe.id,
                    category=probe.category,
                    question=probe.question,
                    queries=queries,
                    recorded=recorded,
                    gold=gold,
                    exclude=list(check.must_exclude),
                    store=index,
                    gold_saved=bool(gold) and _has(docs, gold),
                )
            )
    return bench


def _first_at(text: str, values: list[str]) -> int | None:
    norm = f" {normalize(text)} "
    found = [norm.find(f" {normalize(v)} ") for v in values if normalize(v)]
    found = [i for i in found if i >= 0]
    return min(found) if found else None


def score(bench: Bench, cfg: LookupConfig, query_source: str = "model") -> dict:
    """Rates per category for `cfg`. `query_source` "question" uses the probe's own question as
    the one query: a view with varied natural wording, less tied to the models' query habits."""
    stores = [MemoryStore.from_dict(s) for s in bench.stores]
    rows: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for case in bench.cases:
        queries = [case.question] if query_source == "question" else case.queries
        if not queries:
            continue
        store = stores[case.store]
        outputs = [lookup_text(store, q, cfg) for q in queries]
        row = rows[case.category]
        row["probes"] += 1
        row["tokens"] += sum(count_tokens(o) for o in outputs) / len(outputs)
        if query_source == "model" and cfg == ORIGINAL:
            row["replayed"] += len(case.recorded)
            row["replay_match"] += sum(o == r for o, r in zip(outputs, case.recorded, strict=False))
        if case.category == "abstain":
            if case.exclude:
                row["with_exclude"] += 1
                row["false_hit"] += any(_has(o, case.exclude) for o in outputs)
            continue
        if not case.gold_saved:
            continue
        row["saved"] += 1
        found = [o for o in outputs if _has(o, case.gold)]
        row["found"] += bool(found)
        best = None
        for q in queries:
            for i, hit in enumerate(rank(store, q, cfg)):
                if _has(f"{hit.key} {hit.text or ''}", case.gold):
                    best = i if best is None else min(best, i)
                    break
        if best is not None:
            row["mrr"] += 1 / (best + 1)
            for k in HIT_KS:
                row[f"hit@{k}"] += best < k
        if case.exclude and found:
            row["found_with_exclude"] += 1
            gold_at = _first_at(found[0], case.gold)
            wrong_at = _first_at(found[0], case.exclude)
            row["wrong_first"] += (
                wrong_at is not None and gold_at is not None and wrong_at < gold_at
            )
    summary = {}
    for category, row in sorted(rows.items()):
        out: dict[str, float] = {"probes": int(row["probes"])}
        out["tokens"] = round(row["tokens"] / row["probes"], 1) if row["probes"] else 0.0
        if row["replayed"]:
            out["replay_match"] = round(row["replay_match"] / row["replayed"], 4)
        if category == "abstain":
            out["with_exclude"] = int(row["with_exclude"])
            if row["with_exclude"]:
                out["false_hit"] = round(row["false_hit"] / row["with_exclude"], 4)
        else:
            saved = row["saved"] or 1
            out["saved"] = int(row["saved"])
            for name in ("found", "mrr", *(f"hit@{k}" for k in HIT_KS)):
                out[name] = round(row[name] / saved, 4)
            if row["found_with_exclude"]:
                out["wrong_first"] = round(row["wrong_first"] / row["found_with_exclude"], 4)
        summary[category] = out
    return summary


def headline(summary: dict) -> dict:
    """The numbers the stopping rule reads: found over recall+update, and the guards."""
    scored = [summary[c] for c in SCORED if c in summary]
    saved = sum(r["saved"] for r in scored) or 1
    found = sum(r["found"] * r["saved"] for r in scored) / saved
    probes = sum(r["probes"] for r in scored) or 1
    tokens = sum(r["tokens"] * r["probes"] for r in scored) / probes
    upd = summary.get("update", {})
    return {
        "found": round(found, 4),
        "update_found": upd.get("found"),
        "update_wrong_first": upd.get("wrong_first"),
        "false_hit": summary.get("abstain", {}).get("false_hit"),
        "tokens": round(tokens, 1),
    }
