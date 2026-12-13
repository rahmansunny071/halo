"""Build the external eval sets: `python -m memory_agent.external.build <command>`.

    convert  --lme longmemeval_s.json --locomo locomo10.json --out DIR [--lme-n 100 --seed 0]
    augment  --lme ... --locomo ... --out DIR [--per-locomo 5 --lme-forget 40 --cap 3]
             [--dry-run]   # dry run: pick candidates and print the call count, no API calls
    report   RUN_DIR [RUN_DIR ...]   # per-type accuracy + LoCoMo token F1 (see score.py)

Outputs (all outside git, like memops data):
    longmemeval_s100.jsonl, locomo10.jsonl                  raw external episodes
    longmemeval_s100_forget.jsonl, locomo10_forget.jsonl    + Nebius forget/leak/control probes
    generations.jsonl   every model reply, cached so a rerun never pays twice
    manifest.json       source hashes, licenses, ids, counts, generated_with
Eval-only data: never train on any of it.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from memory_agent.external import forget, locomo, longmemeval
from memory_agent.external.common import sha256
from memory_agent.schema import Episode, Probe, dump_episodes, load_episodes
from memory_agent.text import contains

REPO = Path(__file__).resolve().parents[3]
LICENSES = {
    "longmemeval": "MIT (xiaowu0162/longmemeval); haystack filler from ShareGPT/UltraChat",
    "locomo": "CC BY-NC 4.0 (snap-research/locomo)",
}
NAMES = {  # dataset names proposed for the overlays
    "longmemeval": "longmemeval-memops",
    "locomo": "locomo-memops",
}
DEFAULT_MODEL = "openai/gpt-oss-120b"
NEBIUS = ("https://api.studio.nebius.com/v1/", "NEBIUS_API_KEY", 0.15, 0.60)


def _out(path: Path) -> Path:
    path = path.resolve()
    if REPO in path.parents or path == REPO:
        raise SystemExit(f"--out {path} is inside the repo; data must stay outside git")
    path.mkdir(parents=True, exist_ok=True)
    return path


def cmd_convert(args: argparse.Namespace) -> None:
    out = _out(args.out)
    lme_all = longmemeval.load(args.lme)
    picked = longmemeval.sample(lme_all, args.lme_n, args.seed)
    lme_eps = [longmemeval.to_episode(x) for x in picked]
    loc_eps = [e for s in locomo.load(args.locomo) for e in locomo.to_episodes(s)]
    dump_episodes(lme_eps, out / f"longmemeval_s{args.lme_n}.jsonl")
    dump_episodes(loc_eps, out / "locomo10.jsonl")
    strata: dict[str, int] = {}
    for x in picked:
        strata[longmemeval.stratum(x)] = strata.get(longmemeval.stratum(x), 0) + 1
    manifest = {
        "sources": {
            "longmemeval": {"file": args.lme.name, "sha256": sha256(args.lme),
                            "items": len(lme_all), "license": LICENSES["longmemeval"]},
            "locomo": {"file": args.locomo.name, "sha256": sha256(args.locomo),
                       "license": LICENSES["locomo"]},
        },
        "longmemeval_sample": {"n": len(picked), "seed": args.seed, "strata": strata,
                               "question_ids": [x["question_id"] for x in picked]},
        "locomo": {"episodes": len(loc_eps), "probes": sum(len(e.probes) for e in loc_eps)},
        "eval_only": True,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"longmemeval: {len(lme_eps)} episodes, strata {strata}")
    print(f"locomo: {len(loc_eps)} episodes, {manifest['locomo']['probes']} probes")


# ---- candidates ---------------------------------------------------------------------------------

_FIRST_PERSON = re.compile(r"\b(I|I'm|I've|I'd|my|My|we|our)\b")


def locomo_candidates(samples: list[dict], episodes: list[Episode], per: int, seed: int):
    """(episode, candidates, controls) per perspective episode: single-hop facts the user said."""
    by_id = {e.id: e for e in episodes}
    for sample in samples:
        conv = sample["conversation"]
        sid = str(sample["sample_id"])
        turns = {t["dia_id"]: (n, t) for n in locomo.session_keys(conv)
                 for t in conv[f"session_{n}"]}
        for me in (conv["speaker_a"], conv["speaker_b"]):
            ep = by_id.get(f"locomo-{sid}-{me.lower()}")
            if ep is None:
                continue
            probes = {p.id: p for p in ep.probes}
            pool = []
            for i, qa in enumerate(sample["qa"]):
                pid = f"locomo-{sid}-q{i}"
                ev = locomo._evidence(qa)
                if qa["category"] != 4 or pid not in probes or len(ev) != 1 or ev[0] not in turns:
                    continue
                n, turn = turns[ev[0]]
                answer = str(qa.get("answer", ""))
                if turn["speaker"] != me or len(answer.split()) > 8:
                    continue
                pool.append((pid, n, turn, qa, answer))
            rng = random.Random(f"{seed}:{ep.id}")
            rng.shuffle(pool)
            usable = [x for x in pool if contains(x[2]["text"], x[4])]
            cands = []
            for pid, n, turn, qa, answer in usable[: per * 2]:  # 2x: some fail validation
                cands.append(forget.Candidate(
                    episode_id=ep.id, item_id=f"{sid}#{turn['dia_id']}", speaker=me,
                    turn=locomo.turn_text(turn), evidence_session=f"s{n}",
                    question=qa["question"], answer=answer, extra={"probe_id": pid},
                ))
            controls = [(probes[pid], f"s{n}") for pid, n, *_ in pool if pid in probes]
            yield ep, cands, controls


def lme_candidates(items: list[dict], episodes: list[Episode], n_eps: int, seed: int,
                   per: int = 6):
    """(episode, candidates, controls): a personal user turn outside the answer sessions."""
    by_qid = {x["question_id"]: x for x in items}
    eligible = [e for e in episodes if not longmemeval.is_abstention(by_qid[e.source.external_ids[0]])]
    chosen = longmemeval.stratified_sample(
        eligible, lambda e: by_qid[e.source.external_ids[0]]["question_type"], n_eps, seed
    )
    for ep in chosen:
        item = by_qid[ep.source.external_ids[0]]
        answer_sessions = set(item.get("answer_session_ids") or [])
        pool = []
        for sid, turns in zip(item["haystack_session_ids"], item["haystack_sessions"], strict=True):
            if sid in answer_sessions:
                continue
            for t in turns:
                text = str(t.get("content", ""))
                if t.get("role") == "user" and 60 <= len(text) <= 600 and _FIRST_PERSON.search(text):
                    pool.append((sid, text))
        rng = random.Random(f"{seed}:{ep.id}")
        rng.shuffle(pool)
        cands = [
            forget.Candidate(episode_id=ep.id, item_id=f"{item['question_id']}#{sid}#{k}",
                             speaker="user", turn=text, evidence_session=sid)
            for k, (sid, text) in enumerate(pool[:per])
        ]
        yield ep, cands, [(ep.probes[0], "answer")]


# ---- generation ---------------------------------------------------------------------------------

class Generator:
    """Calls the model once per candidate prompt; replies are cached in generations.jsonl."""

    def __init__(self, out: Path, model: str, cap: float, dry_run: bool) -> None:
        self.path = out / "generations.jsonl"
        self.model = model
        self.dry_run = dry_run
        self.cache: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["reply"]
        self.lock = threading.Lock()
        self.calls = self.failures = 0
        self.client = self.meter = None
        if not dry_run:
            import budget  # repo root on sys.path (run from memory-agent/)
            from openai import OpenAI

            base_url, key_env, p_in, p_out = NEBIUS
            env = budget.load_env()
            key = os.environ.get(key_env) or env.get(key_env)
            if not key:
                raise SystemExit(f"{key_env} is not set (halo-private/.env)")
            self.client = OpenAI(base_url=base_url, api_key=key, max_retries=4)
            self.meter = budget.SpendMeter("nebius", p_in, p_out, env=env, purpose="data",
                                           run_cap=cap)

    def ask(self, key: str, prompt: str) -> str | None:
        if key in self.cache:
            return self.cache[key]
        if self.dry_run:
            return None
        from openai import OpenAIError

        self.meter.check()
        with self.lock:
            self.calls += 1
        try:
            r = self.client.chat.completions.create(
                model=self.model, messages=[{"role": "user", "content": prompt}],
                temperature=0.7, max_tokens=2048,
            )
        except OpenAIError as e:
            with self.lock:
                self.failures += 1
            print(f"  call failed for {key}: {e}", file=sys.stderr)
            return None
        if r.usage:
            self.meter.add(r.usage.prompt_tokens, r.usage.completion_tokens)
        reply = r.choices[0].message.content or ""
        with self.lock:
            self.cache[key] = reply
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": self.model, "reply": reply}) + "\n")
        return reply


def _augment_one(gen: Generator, ep: Episode, cands, controls, want: int, prefix: bool, seed: int):
    items, used_sessions = [], set()
    for c in cands:
        if len(items) >= want:
            break
        reply = gen.ask(f"{c.episode_id}|{c.item_id}", forget.generate_prompt(c))
        g = forget.parse(reply) if reply else None
        item = forget.build_item(c, g, ep) if g else None
        if item:  # second, independent call: does the question's answer contain the values?
            check = gen.ask(f"verify|{c.episode_id}|{c.item_id}",
                            forget.verify_prompt(c, item["question"]))
            item = forget.verify_item(c, item, forget.parse_verdict(check), ep)
        if item:
            item["evidence_session"] = c.evidence_session
            items.append(item)
            used_sessions.add(c.evidence_session)
    if not items:
        return None, 0
    forgotten = [v for it in items for v in it["values"]]
    free = [p for p, s in controls if s not in used_sessions
            and not any(contains(p.check.reference_answer or "", v) for v in forgotten)]
    control_map: dict[str, Probe] = {}
    for k, it in enumerate(items):
        if free:
            probe = free[k % len(free)]
            it["control_id"] = probe.id
            control_map[probe.id] = probe
    return forget.augmented_episode(
        ep, items, control_map, ep.source.persona if prefix else None, gen.model, seed
    ), len(items)


def cmd_augment(args: argparse.Namespace) -> None:
    out = _out(args.out)
    lme_path = out / f"longmemeval_s{args.lme_n}.jsonl"
    loc_eps = load_episodes(out / "locomo10.jsonl")
    lme_eps = load_episodes(lme_path)
    jobs = [(ep, c, k, args.per_locomo, True) for ep, c, k in
            locomo_candidates(locomo.load(args.locomo), loc_eps, args.per_locomo, args.seed)]
    jobs += [(ep, c, k, 1, False) for ep, c, k in
             lme_candidates(longmemeval.load(args.lme), lme_eps, args.lme_forget, args.seed,
                            args.lme_cands)]
    prompts = 2 * sum(len(c) for _, c, *_ in jobs)  # generation + verification
    print(f"{len(jobs)} episodes, up to {prompts} calls (generate + verify) "
          f"(~{prompts * 1.0:.0f}k in / ~{prompts * 1.2:.0f}k out tokens, "
          f"~${prompts * (1000 * 0.15 + 1200 * 0.60) / 1e6:.2f} at list price)")
    gen = Generator(out, args.model, args.cap, args.dry_run)
    if args.dry_run:
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda j: _augment_one(gen, *j, args.seed), jobs))
    loc = [e for (e, _), j in zip(results, jobs, strict=True) if e and j[4]]
    lme = [e for (e, _), j in zip(results, jobs, strict=True) if e and not j[4]]
    dump_episodes(loc, out / "locomo10_forget.jsonl")
    dump_episodes(lme, out / f"longmemeval_s{args.lme_n}_forget.jsonl")
    n_loc = sum(n for (e, n), j in zip(results, jobs, strict=True) if e and j[4])
    n_lme = sum(n for (e, n), j in zip(results, jobs, strict=True) if e and not j[4])
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["forget"] = {
        "generated_with": [args.model], "provider": "nebius",
        "locomo": {"name": NAMES["locomo"], "episodes": len(loc), "items": n_loc,
                   "license": "CC BY-NC 4.0 (inherits LoCoMo)"},
        "longmemeval": {"name": NAMES["longmemeval"], "episodes": len(lme), "items": n_lme,
                        "license": "CC BY 4.0 overlay; LongMemEval itself is MIT"},
        "calls": gen.calls, "failed_calls": gen.failures,
        "spent_usd": round(gen.meter.run_spent, 4) if gen.meter else 0,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["forget"], indent=1))


NOMEM_PROMPT = "Answer this question in one or two short sentences:\n\n{question}"


def nomem_excluded(eps: list[Episode], ask) -> list[str]:
    """Forget-item probe ids to exclude: a model asked the item's forget or leak question with no
    memory at all answers with one of the item's values, so `must_exclude` would flag a model
    for a 'leak' that general knowledge explains. All of the item's probes (forget, leak,
    control) go together."""
    out = []
    for ep in eps:
        by_k: dict[str, list] = {}
        for p in ep.probes:
            k = p.id.rsplit("-", 1)[1][1:]
            by_k.setdefault(k, []).append(p)
        for probes in by_k.values():
            checks = [p for p in probes if p.nuance in ("EXT-forget", "EXT-leak")]
            values = checks[0].check.must_exclude if checks else []
            for p in checks:
                answer = ask(f"nomem|{p.id}", NOMEM_PROMPT.format(question=p.question))
                if answer is None:
                    raise SystemExit(f"no answer for {p.id}; rerun (cached answers are kept)")
                if any(contains(answer, v) for v in values):
                    out += [q.id for q in probes]
                    break
    return out


def cmd_leakcheck(args: argparse.Namespace) -> None:
    out = _out(args.out)
    files = {f: load_episodes(out / f) for f in args.files}
    n = sum(1 for eps in files.values() for e in eps for p in e.probes
            if p.nuance in ("EXT-forget", "EXT-leak"))
    print(f"up to {n} no-memory calls (~${n * (100 * 0.15 + 300 * 0.60) / 1e6:.3f} at list price)")
    gen = Generator(out, args.model, args.cap, args.dry_run)
    if args.dry_run:
        return
    report = {}
    for name, eps in files.items():
        drop = nomem_excluded(eps, gen.ask)
        report[name] = drop
        items = sum(1 for e in eps for p in e.probes if p.nuance == "EXT-forget")
        gone = sum(1 for x in drop if x.rsplit("-", 1)[1].startswith("f"))
        print(f"{name}: {gone} of {items} items fail the no-memory check")
        if name in args.filter:
            kept = []
            for e in eps:
                probes = [p for p in e.probes if p.id not in drop]
                if any(p.nuance == "EXT-forget" for p in probes):
                    kept.append(e.model_copy(update={"probes": probes}))
            dump_episodes(kept, out / name)
            print(f"  rewrote {name}: {len(kept)} episodes")
    path = out / "excluded_probes.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update({k: v for k, v in report.items() if k not in args.filter})
    path.write_text(json.dumps(old, indent=1))
    print(f"calls {gen.calls}, failed {gen.failures}, "
          f"spent ${gen.meter.run_spent if gen.meter else 0:.4f}; exclusions in {path}")


def cmd_report(args: argparse.Namespace) -> None:
    from memory_agent.external import score

    for run in args.runs:
        exclude: set[str] = set()
        if args.exclude:
            exclude = {x for ids in json.loads(args.exclude.read_text()).values() for x in ids}
        print(json.dumps(score.report(run, args.data, exclude), indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("convert", "augment"):
        s = sub.add_parser(name)
        s.add_argument("--lme", type=Path, required=True)
        s.add_argument("--locomo", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--lme-n", type=int, default=100)
        s.add_argument("--seed", type=int, default=0)
    a = sub.choices["augment"]
    a.add_argument("--per-locomo", type=int, default=5, help="forget items per LoCoMo episode")
    a.add_argument("--lme-forget", type=int, default=40, help="LongMemEval episodes to augment")
    a.add_argument("--lme-cands", type=int, default=6, help="candidate turns per LME episode")
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--cap", type=float, default=3.0, help="most this run may spend, $")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("runs", type=Path, nargs="+")
    r.add_argument("--data", type=Path, default=None, help="episodes JSONL, for reference answers")
    r.add_argument("--exclude", type=Path, default=None,
                   help="excluded_probes.json from `leakcheck`: probes left out of the scores")
    lk = sub.add_parser("leakcheck")
    lk.add_argument("--out", type=Path, required=True, help="the folder holding the forget files")
    lk.add_argument("--files", nargs="+", required=True)
    lk.add_argument("--filter", nargs="*", default=[],
                    help="files to rewrite without the failing items (others go to the exclude list)")
    lk.add_argument("--model", default=DEFAULT_MODEL)
    lk.add_argument("--cap", type=float, default=0.5)
    lk.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    {"convert": cmd_convert, "augment": cmd_augment, "report": cmd_report,
     "leakcheck": cmd_leakcheck}[args.cmd](args)


if __name__ == "__main__":
    main()
