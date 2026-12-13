"""Checkers for allenai/RLVR-IFeval's `ground_truth` constraints (IFEval style, open-instruct).

`check(ground_truth, constraint_text, response)` returns True, False, or None when the constraint
is one we don't check (the row is then dropped, never kept unchecked). Relations ("at least",
"less than", ...) come from the `quantifier` field or, when it is empty, from the constraint's own
wording, since the dataset leaves `quantifier` empty on most rows. Written for the self-distilled
general rows of SFT v3, not as an IFEval scorer: our IFEval number stays lm-eval's.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

RELATIONS = (
    ("at least", lambda a, n: a >= n),
    ("at most", lambda a, n: a <= n),
    ("less than", lambda a, n: a < n),
    ("fewer than", lambda a, n: a < n),
    ("more than", lambda a, n: a > n),
    ("exactly", lambda a, n: a == n),
)


def relation(quantifier: str | None, constraint: str) -> Callable[[int, int], bool] | None:
    """From `quantifier`; from the constraint's wording only when it names one relation (the
    dataset's templates often read "at least / around / at most", which says nothing)."""
    if quantifier:
        text = quantifier.lower()
    elif " / " in (constraint or ""):
        return None
    else:
        text = (constraint or "").lower()
    for word, fn in RELATIONS:
        if word in text:
            return fn
    return None


def words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def strip_fences(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^```(?:json|JSON)?\s*", "", t)
    return re.sub(r"\s*```$", "", t).strip()


def _paragraphs_divider(text: str) -> list[str]:
    return [p for p in re.split(r"\s?\*\s\*\s\*\s?", text) if p.strip()]


def check(gt: dict, constraint: str, response: str) -> bool | None:  # noqa: PLR0911, PLR0912
    f = gt.get("func_name")
    n = gt.get("N")
    rel = relation(gt.get("quantifier"), constraint)
    low = response.lower()
    if f == "validate_lowercase":
        return response == response.lower()
    if f == "validate_uppercase":
        return response == response.upper()
    if f == "validate_no_commas":
        return "," not in response
    if f == "validate_title":
        return re.search(r"<<[^\n]+>>", response) is not None
    if f == "validate_quotation":
        t = response.strip()
        return len(t) > 1 and t[0] == '"' and t[-1] == '"'
    if f == "validate_end":
        end = gt.get("end_phrase")
        return bool(end) and response.strip().endswith(end.strip())
    if f == "verify_postscript":
        marker = gt.get("postscript_marker")
        return bool(marker) and marker in response
    if f == "verify_keywords":
        kws = gt.get("keyword_list") or []
        return bool(kws) and all(k.lower() in low for k in kws)
    if f == "validate_forbidden_words":
        bad = gt.get("forbidden_words") or []
        return bool(bad) and not any(re.search(rf"\b{re.escape(w.lower())}\b", low) for w in bad)
    if f == "validate_json_format":
        try:
            json.loads(strip_fences(response))
        except ValueError:
            return False
        return True
    if f == "validate_two_responses":
        parts = [p.strip() for p in response.split("******")]
        return len(parts) == 2 and all(parts) and parts[0] != parts[1]
    if f == "validate_repeat_prompt":
        orig = gt.get("original_prompt") or ""
        # the stored prompt still holds the instruction, which is not part of what to repeat
        cut = orig.find("First, repeat the request")
        orig = (orig[:cut] if cut >= 0 else orig).strip()
        return bool(orig) and response.strip().lower().startswith(orig.lower())
    if f == "validate_choice":
        opts = gt.get("options")
        if not opts:
            return None
        if isinstance(opts, str):
            quoted = [a or b for a, b in re.findall(r"'([^']+)'|\"([^\"]+)\"", opts)]
            flat = quoted or re.split(r"\s+or\s+|,\s*", opts.strip().strip("()"))
        else:
            flat = list(opts)
        return any(c.strip() and c.strip() in response for c in flat)
    if not isinstance(n, int):
        return None
    if f == "verify_paragraph_count":
        return len(_paragraphs_divider(response)) == n
    if f == "validate_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n", response.strip()) if p.strip()]
        i, first = gt.get("i"), (gt.get("first_word") or "").lower()
        if len(paras) != n or not isinstance(i, int) or not first or not 1 <= i <= n:
            return False
        return (words(paras[i - 1].lower()) or [""])[0] == first
    if f == "validate_placeholders":
        return len(re.findall(r"\[[^\]]+\]", response)) >= n
    if f == "verify_bullet_points":
        return len(re.findall(r"^\s*[*-]\s", response, flags=re.M)) == n
    if f == "validate_highlighted_sections":
        return len(re.findall(r"\*[^\n*]+\*", response)) >= n
    if f == "validate_sections":
        splitter = gt.get("section_splitter")
        if not splitter:
            return None
        return len(re.findall(rf"{re.escape(splitter)}\s*\d+", response)) == n
    if rel is None:
        return None
    if f == "validate_word_constraint":
        return rel(len(words(response)), n)
    if f == "verify_sentence_constraint":
        return rel(len(sentences(response)), n)
    if f == "verify_keyword_frequency":
        w = (gt.get("word") or "").lower()
        return bool(w) and rel(len(re.findall(rf"\b{re.escape(w)}\b", low)), n)
    if f == "verify_letter_frequency":
        letter = (gt.get("letter") or "").lower()
        return len(letter) == 1 and rel(low.count(letter), n)
    if f == "validate_frequency_capital_words":
        return rel(sum(1 for w in words(response) if len(w) > 1 and w.isupper()), n)
    return None
