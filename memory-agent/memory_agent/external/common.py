"""Shared helpers for the external converters: dates, stratified sampling, hashing."""

from __future__ import annotations

import datetime as dt
import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

_MONTHS = {
    m.lower(): i
    for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July", "August",
         "September", "October", "November", "December"],
        start=1,
    )
}  # fmt: skip


def lme_date(text: str) -> str:
    """LongMemEval dates look like `2023/05/20 (Sat) 02:21`; keep the ISO date."""
    m = re.match(r"\s*(\d{4})/(\d{1,2})/(\d{1,2})", text)
    if not m:
        raise ValueError(f"unrecognized LongMemEval date {text!r}")
    return dt.date(int(m[1]), int(m[2]), int(m[3])).isoformat()


def locomo_date(text: str) -> str:
    """LoCoMo dates look like `1:56 pm on 8 May, 2023`; keep the ISO date."""
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", text)
    if not m or m[2].lower() not in _MONTHS:
        raise ValueError(f"unrecognized LoCoMo date {text!r}")
    return dt.date(int(m[3]), _MONTHS[m[2].lower()], int(m[1])).isoformat()


def next_day(iso: str, days: int = 1) -> str:
    return (dt.date.fromisoformat(iso) + dt.timedelta(days=days)).isoformat()


def stratified_sample(
    items: Sequence[T], stratum: Callable[[T], str], n: int, seed: int
) -> list[T]:
    """`n` items, each stratum in proportion to its size (largest remainder, at least one each).

    Deterministic for a seed: items are sorted within a stratum by their position, shuffled with a
    per-stratum RNG, and the first k taken. Returned in the input order.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(items):
        groups[stratum(item)].append(i)
    if n >= len(items):
        return list(items)
    total = len(items)
    quotas = {k: n * len(v) / total for k, v in groups.items()}
    counts = {k: max(1, int(q)) for k, q in quotas.items()}
    left = n - sum(counts.values())
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - int(quotas[k])), k)):
        if left <= 0:
            break
        if counts[k] < len(groups[k]):
            counts[k] += 1
            left -= 1
    chosen: list[int] = []
    for k in sorted(groups):
        idx = list(groups[k])
        random.Random(f"{seed}:{k}").shuffle(idx)
        chosen.extend(idx[: counts[k]])
    return [items[i] for i in sorted(chosen)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
