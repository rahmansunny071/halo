"""From per-item log-probabilities to the decision-point proxy, its bootstrap CI and the gate.

An item's score is the probability of its gold candidate, normalized over its candidates (and,
for `act` items, times the probability the turn opens with a tool call). A group keeps its best
slot (`session_forget`) or its worst (`session_noforget`, scored as 1 - P(forget)). The proxy is
the macro mean over kinds, so one plentiful kind cannot drown the rest.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from memory_agent.weightedit.edits import EditSpec
from memory_agent.weightedit.items import KINDS, DecisionItem


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    group: str
    episode_id: str
    source: str
    kind: str
    category: str
    p_gold: float  # gold's share of the candidates' probability
    p_tool: float | None  # P(first assistant token is <tool_call>), for act items


def softmax_gold(logprobs: list[float], gold: int) -> float:
    top = max(logprobs)
    weights = [math.exp(lp - top) for lp in logprobs]
    return weights[gold] / sum(weights)


def item_value(score: ItemScore) -> float:
    value = score.p_gold * (score.p_tool if score.p_tool is not None else 1.0)
    return 1.0 - value if score.kind == "session_noforget" else value


def group_values(scores: list[ItemScore]) -> list[tuple[ItemScore, float]]:
    """One value per group: the best slot for a forget session, the worst slot otherwise."""
    groups: dict[str, list[ItemScore]] = defaultdict(list)
    for s in scores:
        groups[s.group].append(s)
    out = []
    for members in groups.values():
        values = [item_value(m) for m in members]
        if members[0].kind == "session_forget":
            out.append((members[0], max(values)))
        else:
            out.append((members[0], min(values)))
    return out


def summarize(scores: list[ItemScore]) -> dict:
    """Kind and category means, and the proxy (macro mean over the kinds present)."""
    by_kind: dict[str, list[float]] = defaultdict(list)
    by_cat: dict[str, list[float]] = defaultdict(list)
    by_source: dict[str, list[float]] = defaultdict(list)
    for head, value in group_values(scores):
        by_kind[head.kind].append(value)
        by_source[head.source].append(value)
        if head.kind in ("probe_search", "final_answer"):
            by_cat[f"{head.kind}/{head.category}"].append(value)
    kinds = {k: sum(v) / len(v) for k, v in by_kind.items()}
    return {
        "proxy": sum(kinds.values()) / len(kinds) if kinds else float("nan"),
        "kinds": {k: kinds[k] for k in KINDS if k in kinds},
        "counts": {k: len(by_kind[k]) for k in KINDS if k in by_kind},
        "categories": {k: sum(v) / len(v) for k, v in sorted(by_cat.items())},
        "sources": {k: sum(v) / len(v) for k, v in sorted(by_source.items())},
    }


def _by_episode(scores: list[ItemScore]) -> dict[str, list[ItemScore]]:
    out: dict[str, list[ItemScore]] = defaultdict(list)
    for s in scores:
        out[s.episode_id].append(s)
    return out


def bootstrap_diff(
    a: list[ItemScore], b: list[ItemScore], n: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """Proxy(b) - proxy(a) and its 95% CI, resampling episodes (paired: same items in both)."""
    ea, eb = _by_episode(a), _by_episode(b)
    episodes = sorted(set(ea) & set(eb))
    if not episodes:
        raise ValueError("the two score sets share no episode; score them on one item file")
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        pick = [rng.choice(episodes) for _ in episodes]
        sa = [s for e in pick for s in ea[e]]
        sb = [s for e in pick for s in eb[e]]
        diffs.append(summarize(sb)["proxy"] - summarize(sa)["proxy"])
    diffs.sort()
    point = (
        summarize([s for e in episodes for s in eb[e]])["proxy"]
        - summarize([s for e in episodes for s in ea[e]])["proxy"]
    )
    return point, diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def gate(ordered: list[tuple[str, list[ItemScore]]], n: int = 1000) -> dict:
    """The L10.1 gate: each model scores above the one before it, with a CI above zero."""
    steps = []
    for (name_a, a), (name_b, b) in zip(ordered, ordered[1:], strict=False):
        point, lo, hi = bootstrap_diff(a, b, n=n)
        steps.append(
            {"from": name_a, "to": name_b, "diff": point, "ci95": [lo, hi], "separated": lo > 0}
        )
    return {
        "order": [name for name, _ in ordered],
        "proxy": {name: summarize(s)["proxy"] for name, s in ordered},
        "steps": steps,
        "passed": all(s["separated"] for s in steps),
    }


def score_from_logprobs(
    item: DecisionItem, candidate_logprobs: list[float], p_tool: float | None
) -> ItemScore:
    return ItemScore(
        item_id=item.id,
        group=item.group,
        episode_id=item.episode_id,
        source=item.source,
        kind=item.kind,
        category=item.category,
        p_gold=softmax_gold(candidate_logprobs, item.gold),
        p_tool=p_tool if item.act else None,
    )


def save_scores(scores: list[ItemScore], spec: EditSpec, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{spec.name}.scores.jsonl", "w", encoding="utf-8") as f:
        for s in scores:
            f.write(json.dumps(asdict(s)) + "\n")
    summary = {"spec": json.loads(spec.to_json()), **summarize(scores)}
    (out_dir / f"{spec.name}.summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_scores(path: str | Path) -> list[ItemScore]:
    with open(path, encoding="utf-8") as f:
        return [ItemScore(**json.loads(line)) for line in f if line.strip()]
