"""Contamination checks between splits: persona overlap, exact and MinHash near-duplicates."""

from __future__ import annotations

from collections.abc import Iterable

from datasketch import MinHash, MinHashLSH

from memory_agent.schema import Episode
from memory_agent.text import normalize, words

NUM_PERM = 128


def episode_text(episode: Episode, include_filler: bool = True) -> str:
    """The text a leak between splits would show up in: probes and session turns.

    Episodes of one persona share its filler conversations, so a check within a split leaves
    filler out (`include_filler=False`) and compares evidence and probes only.
    """
    parts = [p.question for p in episode.probes]
    parts += [
        t.text
        for s in episode.sessions
        if include_filler or s.origin != "convomem_filler"
        for t in s.turns
    ]
    return "\n".join(parts)


def minhash(text: str, shingle: int = 5) -> MinHash:
    tokens = words(text)
    m = MinHash(num_perm=NUM_PERM)
    for i in range(max(len(tokens) - shingle + 1, 1)):
        m.update(" ".join(tokens[i : i + shingle]).encode())
    return m


def persona_overlap(a: Iterable[Episode], b: Iterable[Episode]) -> set[str]:
    return {e.source.persona for e in a} & {e.source.persona for e in b} - {None}


def cross_split_duplicates(
    train: list[Episode], test: list[Episode], threshold: float = 0.8
) -> list[tuple[str, str, str]]:
    """(train id, test id, "exact" or "near") for test episodes too close to train.

    Exact matching covers ConvoMem questions only: template probes repeat their wording across
    splits by design, with different values.
    """
    found: list[tuple[str, str, str]] = []
    questions = {
        normalize(p.question): e.id for e in train for p in e.probes if p.nuance.startswith("CM-")
    }
    for e in test:
        for p in e.probes:
            if p.nuance.startswith("CM-") and normalize(p.question) in questions:
                found.append((questions[normalize(p.question)], e.id, "exact"))
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    for e in train:
        lsh.insert(e.id, minhash(episode_text(e)))
    for e in test:
        found += [(t, e.id, "near") for t in lsh.query(minhash(episode_text(e)))]
    return found


def drop_near_duplicates(episodes: list[Episode], threshold: float = 0.9) -> list[Episode]:
    """Keep the first of any group of near-duplicate episodes within one split."""
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    kept = []
    for e in episodes:
        m = minhash(episode_text(e, include_filler=False))
        if lsh.query(m):
            continue
        lsh.insert(e.id, m)
        kept.append(e)
    return kept
