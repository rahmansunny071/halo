"""Contamination audit: is anything we score on also something we train on?

    python -m guardrails.contamination --data <workdir>/data/memops-v0 \\
        --out reports/contamination

Compares `episodes_train.jsonl` against every eval split it finds in `--data` (dev, test,
benchmark, and any `--extra` file). Checks, strongest first:

- persona overlap (the splits are persona-disjoint by design);
- shared ConvoMem conversation ids (`Session.convomem_id`), evidence and filler counted apart;
- exact duplicate turns: normalized turn text of at least `--min-words` (25) words, ignoring
  the augmentation's inserted turns (templates repeat across splits by design, with new values)
  and boilerplate found in `--generic-personas` or more train personas. ConvoMem's generator
  reuses short small talk ("you're welcome, Sarah, have a great day") across personas, so
  shorter shared turns are not evidence of a leak; the 13-gram check covers partial overlap;
- exact duplicate ConvoMem questions (`CM-*` probes);
- near-duplicate sessions and episodes (MinHash over 5-word shingles, Jaccard >= `--near`);
- 13-gram overlap: the share of each eval episode's 13-grams (non-inserted text) seen in train
  (an episode above 20% fails);
- answer priors (a warning): how many eval probes' gold values occur in train for the same
  question, and how often guessing train's most common answer would be right. A floor to beat.

Writes `contamination.json` and `contamination.md`, and exits 1 when a hard check fails, so it
can gate a training or eval run. Rerun it whenever the data is rebuilt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasketch import MinHashLSH

from memory_agent.data.dedup import NUM_PERM, minhash
from memory_agent.schema import Episode, load_episodes
from memory_agent.text import normalize

EVAL_SPLITS = ("dev", "test", "benchmark")
NGRAM = 13


def _h(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def own_turns(episode: Episode) -> Iterator[tuple[str, str]]:
    """(session id, normalized text) of every turn not inserted by augmentation."""
    for s in episode.sessions:
        for t in s.turns:
            if not t.inserted:
                yield s.id, normalize(t.text)


def ngram_hashes(text: str, n: int = NGRAM, keep_mod: int = 1) -> set[int]:
    """Hashes of word n-grams; `keep_mod > 1` keeps a deterministic 1/keep_mod sample."""
    tokens = text.split()
    out = set()
    for i in range(len(tokens) - n + 1):
        h = _h(" ".join(tokens[i : i + n]))
        if h % keep_mod == 0:
            out.add(h)
    return out


def probe_golds(episode: Episode) -> Iterator[tuple[str, str, tuple[str, ...]]]:
    """(probe id, normalized question, sorted normalized gold) for probes with gold values."""
    for p in episode.probes:
        gold = tuple(sorted({normalize(v) for group in p.check.must_include for v in group}))
        if gold:
            yield p.id, normalize(p.question), gold


def _key(question: str, gold: tuple[str, ...]) -> str:
    return question + " || " + " | ".join(gold)


@dataclass
class TrainIndex:
    personas: set[str] = field(default_factory=set)
    convomem_ids: dict[str, str] = field(default_factory=dict)  # id -> train episode
    turns: dict[int, str] = field(default_factory=dict)  # turn hash -> first train episode
    turn_personas: dict[int, set[str]] = field(default_factory=dict)  # turn hash -> personas
    cm_questions: dict[str, str] = field(default_factory=dict)
    answer_keys: dict[str, str] = field(default_factory=dict)
    priors: dict[str, Counter] = field(default_factory=dict)  # question -> Counter of gold
    ngrams: set[int] = field(default_factory=set)
    session_lsh: MinHashLSH | None = None
    episode_lsh: MinHashLSH | None = None


def build_index(train: Iterable[Episode], near: float, min_words: int, keep_mod: int) -> TrainIndex:
    idx = TrainIndex(
        session_lsh=MinHashLSH(threshold=near, num_perm=NUM_PERM),
        episode_lsh=MinHashLSH(threshold=near, num_perm=NUM_PERM),
    )
    for e in train:
        if e.source.persona:
            idx.personas.add(e.source.persona)
        for s in e.sessions:
            if s.convomem_id:
                idx.convomem_ids.setdefault(s.convomem_id, e.id)
        text_by_session: dict[str, list[str]] = defaultdict(list)
        for sid, text in own_turns(e):
            text_by_session[sid].append(text)
            if len(text.split()) >= min_words:
                h = _h(text)
                idx.turns.setdefault(h, e.id)
                idx.turn_personas.setdefault(h, set()).add(e.source.persona or e.id)
        for sid, texts in text_by_session.items():
            joined = " ".join(texts)
            idx.ngrams |= ngram_hashes(joined, keep_mod=keep_mod)
            key = f"{e.id}/{sid}"
            if len(joined.split()) >= 20:
                idx.session_lsh.insert(key, minhash(joined))
        idx.episode_lsh.insert(e.id, minhash(_episode_text(e)))
        for p in e.probes:
            if p.nuance.startswith("CM-"):
                idx.cm_questions.setdefault(normalize(p.question), e.id)
        for _, question, gold in probe_golds(e):
            idx.answer_keys.setdefault(_key(question, gold), e.id)
            idx.priors.setdefault(question, Counter())[gold] += 1
    return idx


def _episode_text(e: Episode) -> str:
    parts = [p.question for p in e.probes] + [t.text for s in e.sessions for t in s.turns]
    return "\n".join(parts)


def _persona_stem(name: str) -> str:
    return name.removesuffix(".json")


def check_split(
    name: str,
    episodes: list[Episode],
    idx: TrainIndex,
    min_words: int,
    keep_mod: int,
    generic_personas: int = 3,
    max_examples: int = 5,
) -> dict:
    personas = {e.source.persona for e in episodes} - {None}
    shared_personas = sorted(personas & idx.personas)
    ids: Counter = Counter()
    id_examples = []
    turn_hits: list[tuple[str, str, str]] = []
    generic_turns = 0
    cm_hits = []
    cm_question_only = 0
    key_hits = []
    prior_hits: Counter = Counter()
    gold_by_nuance: Counter = Counter()
    session_near = []
    episode_near = []
    overlaps: list[tuple[float, str]] = []
    n_turns = n_keys = 0
    for e in episodes:
        for s in e.sessions:
            if s.convomem_id and s.convomem_id in idx.convomem_ids:
                ids[s.origin] += 1
                if len(id_examples) < max_examples:
                    id_examples.append([idx.convomem_ids[s.convomem_id], e.id, s.convomem_id])
        text_by_session: dict[str, list[str]] = defaultdict(list)
        for sid, text in own_turns(e):
            text_by_session[sid].append(text)
            if len(text.split()) >= min_words:
                n_turns += 1
                h = _h(text)
                if h not in idx.turns:
                    continue
                # A turn many train personas share is ConvoMem's generator boilerplate
                # ("of course, I'm here to help"), not a leak of this conversation.
                if len(idx.turn_personas[h]) >= generic_personas:
                    generic_turns += 1
                else:
                    turn_hits.append((idx.turns[h], e.id, text[:120]))
        grams: set[int] = set()
        for sid, texts in text_by_session.items():
            joined = " ".join(texts)
            grams |= ngram_hashes(joined, keep_mod=keep_mod)
            if len(joined.split()) >= 20:
                session_near += [
                    (t, f"{e.id}/{sid}") for t in idx.session_lsh.query(minhash(joined))
                ]
        overlaps.append((len(grams & idx.ngrams) / len(grams) if grams else 0.0, e.id))
        episode_near += [(t, e.id) for t in idx.episode_lsh.query(minhash(_episode_text(e)))]
        golds = {pid: (q, g) for pid, q, g in probe_golds(e)}
        for p in e.probes:
            q = normalize(p.question)
            if p.nuance.startswith("CM-") and q in idx.cm_questions:
                # Same ConvoMem question with the same answer is a leak; the same generic
                # question ("what book is my club reading?") about another persona is not.
                gold = golds.get(p.id, (q, ()))[1]
                if gold and _key(q, gold) in idx.answer_keys:
                    cm_hits.append((idx.cm_questions[q], e.id, p.question[:120]))
                else:
                    cm_question_only += 1
        for pid, (q, gold) in golds.items():
            n_keys += 1
            nuance = next(p.nuance for p in e.probes if p.id == pid)
            gold_by_nuance[nuance] += 1
            if _key(q, gold) in idx.answer_keys:
                key_hits.append(
                    (idx.answer_keys[_key(q, gold)], f"{e.id}:{pid}", _key(q, gold)[:120])
                )
            prior = idx.priors.get(q)
            if prior and prior.most_common(1)[0][0] == gold:
                prior_hits[nuance] += 1
    overlaps.sort(reverse=True)
    rates = [o for o, _ in overlaps]
    hard = {
        "shared_personas": len(shared_personas),
        "shared_convomem_ids": sum(ids.values()),
        "exact_turns": len(turn_hits),
        "exact_cm_questions": len(cm_hits),
        "near_sessions": len(session_near),
        "near_episodes": len(episode_near),
        "episodes_ngram_over_20pct": sum(r > 0.2 for r in rates),
    }
    return {
        "split": name,
        "episodes": len(episodes),
        "personas": len(personas),
        "turns_checked": n_turns,
        "generic_turns_skipped": generic_turns,
        "cm_question_only_matches": cm_question_only,
        "probes_with_gold": n_keys,
        **hard,
        "shared_convomem_ids_by_origin": dict(ids),
        "ngram_overlap_mean": sum(rates) / len(rates) if rates else 0.0,
        "ngram_overlap_max": rates[0] if rates else 0.0,
        "answer_key_collisions": len(key_hits),
        "answer_key_collision_rate": len(key_hits) / n_keys if n_keys else 0.0,
        "prior_guess_hits": sum(prior_hits.values()),
        "prior_guess_rate": sum(prior_hits.values()) / n_keys if n_keys else 0.0,
        "prior_guess_by_nuance": {
            k: [prior_hits[k], gold_by_nuance[k]] for k in sorted(gold_by_nuance)
        },
        "passed": not any(hard.values()),
        "examples": {
            "shared_personas": shared_personas[:max_examples],
            "shared_convomem_ids": id_examples,
            "exact_turns": turn_hits[:max_examples],
            "exact_cm_questions": cm_hits[:max_examples],
            "near_sessions": session_near[:max_examples],
            "near_episodes": episode_near[:max_examples],
            "top_ngram_overlap": [[round(r, 3), i] for r, i in overlaps[:max_examples]],
            "answer_key_collisions": key_hits[:max_examples],
        },
    }


HARD_COLUMNS = (
    ("shared_personas", "personas"),
    ("shared_convomem_ids", "ConvoMem ids"),
    ("exact_turns", "exact turns"),
    ("exact_cm_questions", "CM questions"),
    ("near_sessions", "near sessions"),
    ("near_episodes", "near episodes"),
)


def render_markdown(report: dict) -> str:
    cfg = report["config"]
    lines = [
        "# Contamination audit: train vs eval splits",
        "",
        f"Data: `{cfg['data']}` (train {report['train']['episodes']} episodes, "
        f"{report['train']['personas']} personas). Exact turns need >= {cfg['min_words']} words "
        f"and skip inserted augmentation turns; near duplicates are MinHash Jaccard >= "
        f"{cfg['near']}; n-gram overlap uses {NGRAM}-grams"
        + (f" (1/{cfg['keep_mod']} hash sample)" if cfg["keep_mod"] > 1 else "")
        + ".",
        "",
        f"**Verdict: {'PASS' if report['passed'] else 'FAIL'}**",
        "",
        "| split | episodes | "
        + " | ".join(label for _, label in HARD_COLUMNS)
        + f" | {NGRAM}-gram overlap mean / max | result |",
        "|---|---:|" + "---:|" * len(HARD_COLUMNS) + "---:|---|",
    ]
    for row in report["splits"]:
        lines.append(
            f"| {row['split']} | {row['episodes']} | "
            + " | ".join(str(row[key]) for key, _ in HARD_COLUMNS)
            + f" | {100 * row['ngram_overlap_mean']:.2f}% / {100 * row['ngram_overlap_max']:.1f}%"
            + f" | {'pass' if row['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        "Exact turns skip boilerplate: a turn found in "
        f"{cfg['generic_personas']}+ train personas (ConvoMem's assistant openers and the like). "
        "Skipped per split: "
        + ", ".join(f"{r['split']} {r['generic_turns_skipped']}" for r in report["splits"])
        + ". A ConvoMem question counts only with the same gold answer; same-wording questions "
        "about another persona: "
        + ", ".join(f"{r['split']} {r['cm_question_only_matches']}" for r in report["splits"])
        + ".",
        "",
        "## Answer priors (warning, not a failure)",
        "",
        "Template probes reuse wording across splits by design. *Gold seen in train*: the same "
        "question with the same gold value occurs in train. *Prior guess*: answering every "
        "probe with train's most common gold for that question would match the gold, i.e. what "
        "a model that memorized train's answers gets without reading memory. Compare MemScore "
        "against this floor, and keep it near 1 / (value-pool size).",
        "",
        "| split | probes with gold | gold seen in train | prior guess | prior guess by nuance |",
        "|---|---:|---:|---:|---|",
    ]
    for row in report["splits"]:
        by = ", ".join(f"{k} {h}/{n}" for k, (h, n) in row["prior_guess_by_nuance"].items() if n)
        lines.append(
            f"| {row['split']} | {row['probes_with_gold']} | "
            f"{row['answer_key_collisions']} ({100 * row['answer_key_collision_rate']:.1f}%) | "
            f"{row['prior_guess_hits']} ({100 * row['prior_guess_rate']:.1f}%) | {by} |"
        )
    failing = [r for r in report["splits"] if not r["passed"]]
    for row in failing:
        lines += [
            "",
            f"## {row['split']} examples",
            "",
            "```json",
            json.dumps(row["examples"], indent=1, ensure_ascii=False)[:4000],
            "```",
        ]
    return "\n".join(lines) + "\n"


def audit(
    data: Path,
    near: float = 0.8,
    min_words: int = 25,
    keep_mod: int = 1,
    extra: dict[str, Path] | None = None,
    generic_personas: int = 3,
) -> dict:
    train = load_episodes(data / "episodes_train.jsonl")
    idx = build_index(train, near, min_words, keep_mod)
    paths = {s: data / f"episodes_{s}.jsonl" for s in EVAL_SPLITS}
    paths.update(extra or {})
    rows = [
        check_split(name, load_episodes(path), idx, min_words, keep_mod, generic_personas)
        for name, path in paths.items()
        if path.exists()
    ]
    return {
        "config": {
            "data": str(data),
            "near": near,
            "min_words": min_words,
            "keep_mod": keep_mod,
            "generic_personas": generic_personas,
        },
        "train": {"episodes": len(train), "personas": len(idx.personas)},
        "splits": rows,
        "passed": all(r["passed"] for r in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="folder with episodes_*.jsonl")
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="another eval episodes file to check against train",
    )
    parser.add_argument("--near", type=float, default=0.8, help="MinHash Jaccard threshold")
    parser.add_argument(
        "--min-words",
        type=int,
        default=25,
        help="shortest turn checked exactly (shorter shared turns are small talk)",
    )
    parser.add_argument(
        "--keep-mod",
        type=int,
        default=1,
        help="keep 1/N of n-gram hashes to save memory on large data",
    )
    parser.add_argument(
        "--generic-personas",
        type=int,
        default=3,
        help="a turn in this many train personas is boilerplate, not a leak",
    )
    parser.add_argument("--out", type=Path, default=None, help="folder for the report")
    args = parser.parse_args(argv)
    extra = dict(item.split("=", 1) for item in args.extra)
    report = audit(
        args.data.expanduser(),
        args.near,
        args.min_words,
        args.keep_mod,
        {k: Path(v).expanduser() for k, v in extra.items()},
        args.generic_personas,
    )
    md = render_markdown(report)
    print(md)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "contamination.json").write_text(json.dumps(report, indent=1))
        (args.out / "contamination.md").write_text(md)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
