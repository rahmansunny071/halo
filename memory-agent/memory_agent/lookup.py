"""Lookup v2: the internals of `memory_search`, as named, switchable configurations.

The tool's name, arguments and spec never change; only how it ranks notes and how it prints them.
`ORIGINAL` is the search every reported number so far used, and stays the default everywhere
(training env, eval, MCP server), so the main table is unchanged. A `LookupConfig` turns on the
v2 pieces one at a time, so the offline benchmark (`memory_agent.lookup_bench`) can measure each:

- `stem`: light suffix stemming on both sides (work / works / working match).
- `key_boost`: the key's words count this many extra times (a key is a dense label).
- `k1`, `b`: the BM25 term-saturation and length-normalization settings.
- `fuzzy`: weight of character-trigram similarity between query words and note words.
- `embed`: weight of a general static embedding's cosine similarity above `embed_floor`
  (see `set_embedder`); a note under the floor gets nothing from it.
- `min_score`: a note is a hit only when its mixed score reaches this.
- `min_coverage`: a note is a hit only when the query words it matches carry at least this share
  of the query's total IDF (a word no note holds counts at full IDF), so a note that matches only
  a common word ("live" in "aunt live") is not shown.
- `fill`: when fewer than `fill` notes hit, fill up to `fill` with the newest current notes
  (0 is off); `fill_on_miss_only` fills only when nothing hits.
- `order`: "recency" re-sorts the top hits newest first (the original); "score" keeps the ranking.
- `history`: print each key once, "now: X; before: Y", with keys that share a word side by side.
- `keys_on_miss`: when nothing hits, list the stored keys so the model can search again.

No hand-written synonym list is allowed in here: train and test share probe templates, so one
would fit the benchmark rather than the task.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

from memory_agent.store import MemoryStore, SearchHit, format_hits
from memory_agent.text import search_terms

SUFFIXES = ("ingly", "edly", "ing", "ies", "ied", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    """A light suffix stemmer: work/works/worked/working -> work, lives/lived/living -> liv.

    Crude on purpose: it runs on the notes and the query alike, so it only has to be consistent.
    """
    if len(word) <= 3 or word.isdigit():
        return word
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith(("ss", "us", "is")):
                return word
            base = word[: -len(suffix)]
            if suffix in ("ies", "ied"):
                return base + "y"
            if len(base) >= 4 and base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]  # running -> run, planned -> plan
            return base[:-1] if base.endswith("e") and len(base) > 3 else base
    return word[:-1] if word.endswith("e") else word


def trigrams(word: str) -> set[str]:
    padded = f"#{word}#"
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def trigram_sim(a: str, b: str) -> float:
    """Dice overlap of the two words' character trigrams, 0..1."""
    ta, tb = trigrams(a), trigrams(b)
    return 2 * len(ta & tb) / (len(ta) + len(tb)) if ta and tb else 0.0


@dataclass(frozen=True)
class LookupConfig:
    name: str = "original"
    stem: bool = False
    key_boost: int = 0
    k1: float = 1.2
    b: float = 0.75
    fuzzy: float = 0.0
    fuzzy_floor: float = 0.6
    embed: float = 0.0
    embed_floor: float = 0.3
    min_score: float = 0.0
    min_coverage: float = 0.0
    fill: int = 0
    fill_on_miss_only: bool = False
    order: str = "recency"
    history: bool = False
    keys_on_miss: bool = False

    def but(self, name: str, **changes) -> LookupConfig:
        return replace(self, name=name, **changes)


ORIGINAL = LookupConfig()

# An embedder maps texts to unit vectors (lists of floats). Registered lazily so the default
# install never imports an embedding package.
Embedder = Callable[[list[str]], list[list[float]]]
_EMBEDDER: Embedder | None = None


def set_embedder(embedder: Embedder | None) -> None:
    global _EMBEDDER
    _EMBEDDER = embedder


def embedder() -> Embedder | None:
    """The embedder `set_embedder` installed, if any."""
    return _EMBEDDER


def _terms(text: str, cfg: LookupConfig) -> list[str]:
    terms = search_terms(text)
    return [stem(t) for t in terms] if cfg.stem else terms


def _doc_tokens(hit: SearchHit, body: str, cfg: LookupConfig) -> list[str]:
    tokens = _terms(body, cfg)
    if cfg.key_boost:
        tokens += _terms(hit.key.replace("_", " "), cfg) * cfg.key_boost
    return tokens


def rank(store: MemoryStore, query: str, cfg: LookupConfig, limit: int = 8) -> list[SearchHit]:
    """The hits the tool shows, in the order it shows them (before `history` regrouping)."""
    docs = store._documents()
    terms = _terms(query, cfg)
    if not docs or not (terms or cfg.embed):
        return []
    tokenized = [_doc_tokens(hit, body, cfg) for hit, body in docs]
    avg_len = sum(len(t) for t in tokenized) / len(tokenized) or 1.0
    df = Counter(term for tokens in tokenized for term in set(tokens))
    n = len(docs)
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in set(terms)}
    total_idf = sum(idf.values()) or 1.0
    bm25 = []
    for tokens in tokenized:
        counts = Counter(tokens)
        score = 0.0
        if (
            cfg.min_coverage
            and sum(idf[t] for t in idf if t in counts) / total_idf < cfg.min_coverage
        ):
            bm25.append(0.0)
            continue
        for term in set(terms):
            tf = counts.get(term, 0)
            if tf:
                score += (
                    idf[term]
                    * tf
                    * (cfg.k1 + 1)
                    / (tf + cfg.k1 * (1 - cfg.b + cfg.b * len(tokens) / avg_len))
                )
        bm25.append(score)
    mixed = list(bm25)
    if cfg.fuzzy or cfg.embed:
        top = max(bm25) or 1.0
        mixed = [s / top for s in bm25]  # 0..1, so the other signals mix on one scale
    if cfg.fuzzy and terms:
        for i, tokens in enumerate(tokenized):
            vocab = set(tokens)
            sims = []
            for term in set(terms):
                best = max((trigram_sim(term, w) for w in vocab), default=0.0)
                sims.append(best if best >= cfg.fuzzy_floor else 0.0)
            mixed[i] += cfg.fuzzy * (sum(sims) / len(sims))
    if cfg.embed:
        if _EMBEDDER is None:
            raise RuntimeError(
                f"lookup '{cfg.name}' needs an embedder; call set_embedder (lookup_embed) first"
            )
        vectors = _EMBEDDER([query] + [body for _, body in docs])
        q = vectors[0]
        for i, v in enumerate(vectors[1:]):
            cos = sum(a * b for a, b in zip(q, v, strict=True))
            mixed[i] += cfg.embed * max(0.0, cos - cfg.embed_floor) / (1 - cfg.embed_floor)
    hits: list[SearchHit] = []
    floor = cfg.min_score if (cfg.fuzzy or cfg.embed) else 0.0
    for (hit, _), score in zip(docs, mixed, strict=True):
        if score > floor:
            hit.score = round(score, 4)
            hits.append(hit)
    hits.sort(key=lambda h: h.score, reverse=True)
    top_hits = hits[:limit]
    if cfg.fill and len(top_hits) < cfg.fill and not (cfg.fill_on_miss_only and top_hits):
        shown = {(h.key, h.saved_at) for h in top_hits}
        newest = sorted(
            (h for h, _ in docs if h.status == "current" and (h.key, h.saved_at) not in shown),
            key=lambda h: h.saved_at,
            reverse=True,
        )
        for h in newest[: cfg.fill - len(top_hits)]:
            h.score = 0.0
            top_hits.append(h)
    if cfg.order == "recency":
        top_hits.sort(key=lambda h: h.saved_at, reverse=True)
    return top_hits


def _key_words(key: str) -> set[str]:
    return {stem(w) for w in search_terms(key.replace("_", " "))}


def format_history(store: MemoryStore, hits: list[SearchHit]) -> str:
    """One block per key, in hit order: current value with its date, then older versions.

    Keys that share a word (car, car_model) are printed next to each other, so two notes that
    both say "current" for the same thing are seen together, newest first.
    """
    order: list[str] = []
    for h in hits:
        if h.key not in order:
            order.append(h.key)
    groups: list[list[str]] = []
    placed: set[str] = set()
    for key in order:
        if key in placed:
            continue
        words = _key_words(key)
        group = [key] + [k for k in order if k not in placed and k != key and words & _key_words(k)]
        placed.update(group)
        notes = [store.notes[k] for k in group]
        notes.sort(key=lambda n: n.versions[-1].saved_at if n.versions else "", reverse=True)
        groups.append([n.key for n in notes])
    lines = []
    for group in groups:
        for key in group:
            note = store.notes[key]
            if note.forgotten_at:
                lines.append(f"- [{key}] forgotten on request ({note.forgotten_at}); value erased")
                continue
            cur = note.versions[-1]
            line = f"- [{key}] now: {cur.text} (saved {cur.saved_at})"
            older = note.versions[:-1][::-1]
            if older:
                before = "; ".join(
                    f"{v.text} (saved {v.saved_at}, replaced {v.superseded_at})" for v in older
                )
                line += f". Before: {before}"
            lines.append(line)
    if len(groups) < sum(len(g) for g in groups):
        lines.append("(Notes on the same topic are listed together, newest first.)")
    return "\n".join(lines)


def format_keys(store: MemoryStore) -> str:
    current = [n.key for n in store.notes.values() if n.current is not None]
    return "Saved keys: " + (", ".join(current) if current else "(none)") + "."


def lookup_text(store: MemoryStore, query: str, cfg: LookupConfig, limit: int = 8) -> str:
    """What `memory_search` returns under `cfg`."""
    hits = rank(store, query, cfg, limit)
    if not hits:
        text = "No matching notes."
        if cfg.keys_on_miss and store.current_notes():
            text += " " + format_keys(store)
        return text
    if cfg.history:
        return format_history(store, hits)
    return format_hits(hits)


VARIANTS: dict[str, LookupConfig] = {"original": ORIGINAL}


def register(cfg: LookupConfig) -> LookupConfig:
    VARIANTS[cfg.name] = cfg
    return cfg


def get(name: str) -> LookupConfig:
    try:
        return VARIANTS[name]
    except KeyError:
        raise ValueError(f"unknown lookup '{name}'; known: {', '.join(VARIANTS)}") from None


# The ladder the benchmark climbs, one change per rung.
STEM = register(ORIGINAL.but("a-stem", stem=True))
STEM_SCORE = register(STEM.but("a+f-score-order", order="score"))
for _boost in (1, 2, 3):
    register(STEM_SCORE.but(f"a+f+key{_boost}", key_boost=_boost))
for _cov in (0.3, 0.5):
    register(STEM.but(f"a+cov{_cov}", min_coverage=_cov))
for _w in (0.5, 1.0):
    for _floor in (0.5, 0.7):
        register(STEM.but(f"a+fuzzy{_w}@{_floor}", fuzzy=_w, fuzzy_floor=_floor))
for _fill in (3, 5, 8):
    register(STEM.but(f"a+c-fill{_fill}", fill=_fill))
    register(STEM.but(f"a+c-missfill{_fill}", fill=_fill, fill_on_miss_only=True))
for _w in (0.5, 1.0, 2.0):
    for _floor in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        register(STEM.but(f"a+b-embed{_w}@{_floor}", embed=_w, embed_floor=_floor))
STEM_EMBED = register(STEM.but("ab-embed", embed=1.0, embed_floor=0.2))
register(STEM_EMBED.but("ab+missfill8", fill=8, fill_on_miss_only=True))
register(STEM_EMBED.but("ab+key1", key_boost=1))
register(STEM_EMBED.but("ab+fuzzy", fuzzy=0.5, fuzzy_floor=0.7))
register(STEM_EMBED.but("ab+d-keys", keys_on_miss=True))
register(STEM_EMBED.but("ab+e-history", history=True))
V2 = register(STEM_EMBED.but("v2", keys_on_miss=True, history=True))
