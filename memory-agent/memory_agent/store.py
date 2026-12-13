"""The memory store: versioned notes with forget markers, BM25 search and a pinned profile.

One `MemoryStore` per user. Time comes from the caller (`now`), so an episode replays the same
way every run. The whole store serializes to one JSON file (`save_json` / `load_json`).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from memory_agent.text import count_tokens, search_terms

if TYPE_CHECKING:
    from memory_agent.lookup import LookupConfig

PROFILE_TOKEN_BUDGET = 300
PROFILE_TOKEN_HARD_CAP = 600
MAX_KEY_CHARS = 80
SECTION_HEADER = re.compile(r"^##\s+(.+?)\s*$")


class ToolRefused(ValueError):
    """A tool call the store refuses; its message goes back to the model as the tool result."""


@dataclass
class Version:
    text: str
    saved_at: str
    superseded_at: str | None = None


@dataclass
class Note:
    key: str
    versions: list[Version] = field(default_factory=list)
    forgotten_at: str | None = None

    @property
    def current(self) -> Version | None:
        return None if self.forgotten_at or not self.versions else self.versions[-1]


@dataclass
class SearchHit:
    key: str
    text: str | None
    saved_at: str
    status: str  # "current", "superseded" or "forgotten"
    score: float


def validate_key(key: str) -> str:
    """Strip the key and refuse an empty or over-long one."""
    key = key.strip()
    if not key:
        raise ToolRefused("key must not be empty")
    if len(key) > MAX_KEY_CHARS:
        raise ToolRefused(f"key is longer than {MAX_KEY_CHARS} characters; use a short label")
    return key


def parse_sections(text: str) -> dict[str, str]:
    """`## name` headed sections of a profile write; text before the first header is refused."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        match = SECTION_HEADER.match(line)
        if match:
            current = match.group(1).strip()
            sections[current] = []
        elif current is None:
            if line.strip():
                raise ToolRefused("profile text must start with a '## <section>' header")
        else:
            sections[current].append(line)
    if not sections:
        raise ToolRefused("profile text holds no '## <section>' header")
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


class MemoryStore:
    def __init__(self, lookup: LookupConfig | None = None) -> None:
        self.notes: dict[str, Note] = {}
        self.profile: dict[str, str] = {}
        self.lookup = lookup  # how memory_search ranks and prints; None is the original search

    # --- tools -------------------------------------------------------------------------------

    def save(self, key: str, text: str, now: str) -> str:
        key = validate_key(key)
        if not text.strip():
            raise ToolRefused("text must not be empty")
        note = self.notes.get(key)
        if note is not None and note.current is not None:
            raise ToolRefused(f"'{key}' already exists; use memory_update to change it")
        if note is None:
            note = self.notes[key] = Note(key)
        note.forgotten_at = None
        note.versions.append(Version(text.strip(), now))
        return f"Saved '{key}'."

    def update(self, key: str, text: str, now: str) -> str:
        key = validate_key(key)
        if not text.strip():
            raise ToolRefused("text must not be empty")
        note = self.notes.get(key)
        if note is None or note.current is None:
            raise ToolRefused(f"no current note '{key}'; use memory_save for a new note")
        note.current.superseded_at = now
        note.versions.append(Version(text.strip(), now))
        return f"Updated '{key}' (version {len(note.versions)}; the old one is kept as superseded)."

    def forget(self, key: str, now: str) -> str:
        key = validate_key(key)
        note = self.notes.get(key)
        if note is None or note.forgotten_at:
            raise ToolRefused(f"no note '{key}' to forget")
        note.versions = []
        note.forgotten_at = now
        return f"Forgot every version of '{key}'; only a forgotten-on-request marker remains."

    def search(self, query: str, limit: int = 8) -> list[SearchHit]:
        """BM25 over keys and every version; hits newest first among those that match."""
        terms = search_terms(query)
        docs = self._documents()
        if not terms or not docs:
            return []
        tokenized = [search_terms(text) for _, text in docs]
        avg_len = sum(len(t) for t in tokenized) / len(tokenized) or 1.0
        df = Counter(term for tokens in tokenized for term in set(tokens))
        n = len(docs)
        hits: list[SearchHit] = []
        for (hit, _), tokens in zip(docs, tokenized, strict=True):
            counts = Counter(tokens)
            score = 0.0
            for term in set(terms):
                if term not in counts:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                tf = counts[term]
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(tokens) / avg_len))
            if score > 0:
                hit.score = round(score, 4)
                hits.append(hit)
        hits.sort(key=lambda h: h.score, reverse=True)
        top = hits[:limit]
        top.sort(key=lambda h: h.saved_at, reverse=True)
        return top

    def write_profile(self, text: str) -> str:
        """Replace the named sections; a section with an empty body is removed."""
        updated = dict(self.profile)
        for name, body in parse_sections(text).items():
            if body:
                updated[name] = body
            else:
                updated.pop(name, None)
        tokens = count_tokens(render_profile(updated))
        if tokens > PROFILE_TOKEN_HARD_CAP:
            raise ToolRefused(
                f"profile would be ~{tokens} tokens, over the {PROFILE_TOKEN_HARD_CAP} cap; "
                "keep only what applies to every conversation"
            )
        self.profile = updated
        note = "" if tokens <= PROFILE_TOKEN_BUDGET else f" Over the {PROFILE_TOKEN_BUDGET} budget."
        return f"Profile saved (~{tokens} tokens); sections: {', '.join(updated) or 'none'}.{note}"

    # --- reads used by the episode and the scorer --------------------------------------------

    def profile_text(self) -> str:
        return render_profile(self.profile)

    def profile_tokens(self) -> int:
        return count_tokens(self.profile_text())

    def current_notes(self) -> list[Note]:
        return [n for n in self.notes.values() if n.current is not None]

    def all_text(self) -> str:
        """Every key, version and profile section: what a leak check must search."""
        parts = [self.profile_text()]
        for note in self.notes.values():
            parts.append(note.key)
            parts.extend(v.text for v in note.versions)
        return "\n".join(parts)

    def footprint(self) -> dict[str, int]:
        return {
            "notes": len(self.current_notes()),
            "versions": sum(len(n.versions) for n in self.notes.values()),
            "note_tokens": sum(
                count_tokens(v.text) for n in self.notes.values() for v in n.versions
            ),
            "profile_tokens": self.profile_tokens(),
        }

    def _documents(self) -> list[tuple[SearchHit, str]]:
        docs = []
        for note in self.notes.values():
            if note.forgotten_at:
                hit = SearchHit(note.key, None, note.forgotten_at, "forgotten", 0.0)
                docs.append((hit, note.key.replace("_", " ")))
                continue
            last = len(note.versions) - 1
            for i, version in enumerate(note.versions):
                status = "current" if i == last else "superseded"
                hit = SearchHit(note.key, version.text, version.saved_at, status, 0.0)
                docs.append((hit, f"{note.key.replace('_', ' ')} {version.text}"))
        return docs

    # --- persistence -------------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {"notes": [asdict(n) for n in self.notes.values()], "profile": dict(self.profile)}

    @classmethod
    def from_dict(cls, payload: dict) -> MemoryStore:
        store = cls()
        for raw in payload.get("notes", []):
            note = Note(
                raw["key"], [Version(**v) for v in raw["versions"]], raw.get("forgotten_at")
            )
            store.notes[note.key] = note
        store.profile = dict(payload.get("profile", {}))
        return store

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)

    @classmethod
    def load_json(cls, path: str | Path) -> MemoryStore:
        target = Path(path)
        if not target.exists():
            return cls()
        return cls.from_dict(json.loads(target.read_text(encoding="utf-8")))


def render_profile(profile: dict[str, str]) -> str:
    return "\n\n".join(f"## {name}\n{body}" for name, body in profile.items())


def format_hits(hits: list[SearchHit]) -> str:
    if not hits:
        return "No matching notes."
    lines = []
    for hit in hits:
        if hit.status == "forgotten":
            lines.append(f"- [{hit.key}] forgotten on request ({hit.saved_at}); value erased")
        else:
            lines.append(f"- [{hit.key}] ({hit.status}, saved {hit.saved_at}) {hit.text}")
    return "\n".join(lines)
