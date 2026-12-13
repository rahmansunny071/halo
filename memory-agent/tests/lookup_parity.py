"""The lookup parity fixture: Python's `memory_search` outputs that the demo app's port must match.

`python -m tests.lookup_parity` rewrites `demo-app/src/test/fixtures/lookup_parity.json`;
`tests/test_lookup.py` fails when the file is stale, and `src/test/lookup.test.ts` replays it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from memory_agent import lookup
from memory_agent.lookup import lookup_text, set_embedder
from memory_agent.store import MemoryStore

FIXTURE = (
    Path(__file__).parent.parent / "demo-app" / "src" / "test" / "fixtures" / "lookup_parity.json"
)
VARIANTS = (
    "original",
    "a-stem",
    "a+f-score-order",
    "a+f+key2",
    "a+cov0.3",
    "a+fuzzy0.5@0.7",
    "a+c-fill3",
    "a+c-missfill8",
    "ab-embed",
    "ab+e-history",
    "v2",
)
QUERIES = (
    "work",
    "city",
    "car drive",
    "city live before move",
    "aunt live",
    "dentist appointment",
    "sister",
    "pets",
    "nothing like this",
    "",
)


def letter_embedder(texts: list[str]) -> list[list[float]]:
    """A deterministic stand-in embedder (letter counts, unit length) both languages can run."""
    out = []
    for text in texts:
        counts = [0.0] * 26
        for ch in text.lower():
            if "a" <= ch <= "z":
                counts[ord(ch) - 97] += 1
        norm = math.sqrt(sum(c * c for c in counts)) or 1.0
        out.append([c / norm for c in counts])
    return out


def build_store() -> MemoryStore:
    store = MemoryStore()
    store.save("current_company", "User works at Granite Logistics.", "2026-01-02")
    store.save("location", "User lives in El Paso.", "2026-01-03")
    store.update("location", "User moved to Denver, Colorado.", "2026-02-01")
    store.save("car", "User drives a Honda Civic.", "2026-01-04")
    store.save("car_purchase", "User sold the old car and bought a Fiat 500.", "2026-03-01")
    store.save("sister_location", "User's sister lives in Charleston.", "2026-01-05")
    store.save("pet", "User has a cat named Miso.", "2026-01-06")
    store.save("dentist_appointment", "Dentist appointment on March 3 at 10am.", "2026-01-07")
    store.update(
        "dentist_appointment", "Dentist appointment moved to March 5 at 2pm.", "2026-02-20"
    )
    store.save("old_phone", "User's phone number ends in 1234.", "2026-01-08")
    store.forget("old_phone", "2026-01-09")
    store.write_profile("## Diet\nVegetarian.")
    return store


def build() -> dict:
    store = build_store()
    set_embedder(letter_embedder)
    try:
        cases = [
            {"variant": name, "query": q, "output": lookup_text(store, q, lookup.get(name))}
            for name in VARIANTS
            for q in QUERIES
        ]
    finally:
        set_embedder(None)
    configs = {name: vars(lookup.get(name)) for name in VARIANTS}
    return {"store": store.to_dict(), "configs": configs, "cases": cases}


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE}")
