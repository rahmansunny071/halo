"""Clean an SFT set before training: `python sft_clean.py --in SFT.jsonl --out V2.jsonl`.

CPU only, no model calls. Drops rows that would teach the student a broken habit, and caps
verbatim repeats so a few stock answers don't dominate:

- **ends on a tool result:** the teacher ran out of turns before it replied, so there is no final
  answer to learn;
- **probe without a FINAL line:** a probe conversation whose last reply has no `FINAL:` line that
  `scoring.parse_final` finds;
- **bad tool call:** a call whose arguments are not a JSON object, miss a required field or leave a
  string field empty (an empty `memory_search` query, a `memory_save` with no key);
- **empty assistant turn:** neither text nor tool calls;
- **repeat:** rows whose conversation text (everything but the system prompt) is identical to an
  earlier row's; the first `--keep-repeats` (default 3) of each group are kept.

Rows keep the same keys in the same order, and the output passes `teacher.validate_sft_rows`.
Prints the counts dropped per reason and the rows per category before and after.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from memory_agent.scoring import parse_final
from memory_agent.tools import TOOL_SPECS
from teacher import validate_sft_rows

SPECS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOL_SPECS}


def _text(row: dict) -> str:
    parts = []
    for m in row["messages"]:
        if m["role"] == "system":
            continue
        parts.append(m.get("content") or "")
        for call in m.get("tool_calls") or []:
            parts.append(str(call["function"].get("arguments", "")))
    return "\n".join(parts)


def _bad_call(call: dict) -> bool:
    schema = SPECS.get(call["function"]["name"])
    if schema is None:
        return True
    raw = call["function"].get("arguments")
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return True
    if not isinstance(args, dict):
        return True
    if any(field not in args for field in schema.get("required", [])):
        return True
    props = schema.get("properties", {})
    return any(
        props.get(k, {}).get("type") == "string" and (not isinstance(v, str) or not v.strip())
        for k, v in args.items()
    )


def problem(row: dict) -> str:
    """Why a row should be dropped, or "" to keep it."""
    messages = row["messages"]
    last = messages[-1]
    if last["role"] == "tool":
        return "ends on a tool result"
    for m in messages:
        if m["role"] != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if not calls and not (m.get("content") or "").strip():
            return "empty assistant turn"
        if any(_bad_call(c) for c in calls):
            return "bad tool call"
    if row.get("probe_id") is not None and not parse_final(last.get("content") or "").found:
        return "probe without a FINAL line"
    return ""


def clean(rows: list[dict], keep_repeats: int = 3) -> tuple[list[dict], Counter]:
    dropped: Counter = Counter()
    seen: Counter = Counter()
    kept = []
    for row in rows:
        why = problem(row)
        if not why:
            digest = hashlib.sha1(" ".join(_text(row).lower().split()).encode()).hexdigest()
            seen[digest] += 1
            if seen[digest] > keep_repeats:
                why = "repeat"
        if why:
            dropped[why] += 1
        else:
            kept.append(row)
    return kept, dropped


def categories(rows: list[dict]) -> dict[str, int]:
    return dict(Counter(row.get("category") or "session" for row in rows).most_common())


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="src", type=Path, required=True, help="SFT JSONL to clean")
    parser.add_argument("--out", type=Path, required=True, help="cleaned SFT JSONL to write")
    parser.add_argument("--keep-repeats", type=int, default=3, help="copies kept per repeat group")
    args = parser.parse_args(argv)
    with open(args.src, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    kept, dropped = clean(rows, args.keep_repeats)
    validate_sft_rows(kept)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = {
        "rows_in": len(rows),
        "rows_out": len(kept),
        "dropped": dict(dropped),
        "categories_in": categories(rows),
        "categories_out": categories(kept),
        "episodes_out": len({row["episode_id"] for row in kept}),
    }
    print(json.dumps(stats, indent=1))
    return stats


if __name__ == "__main__":
    main()
