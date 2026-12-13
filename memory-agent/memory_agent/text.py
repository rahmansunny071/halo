"""Text normalization and token counting shared by the store, the scorer and the data code."""

from __future__ import annotations

import re
import unicodedata

WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "s",
        "so",
        "t",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace: the form every match uses."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(WORD.findall(text.lower()))


def words(text: str) -> list[str]:
    return WORD.findall(normalize(text))


def search_terms(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS]


def contains(haystack: str, needle: str) -> bool:
    """Whole-word match of `needle` in `haystack` after normalizing both."""
    n = normalize(needle)
    if not n:
        return False
    return f" {n} " in f" {normalize(haystack)} "


def count_tokens(text: str) -> int:
    """A tokenizer-free token estimate (about 1.3 tokens per word), stable across models.

    Budgets and the logged `tokens_read` use it so runs compare across tokenizers; an API's own
    usage count is logged beside it when the client reports one.
    """
    pieces = re.findall(r"\w+|[^\w\s]", text)
    return round(len(pieces) * 1.3)
