"""Multi-seed MemScore: run eval.py over seeds, aggregate with intervals, write the results table.

Run three seeds of one model (extra eval.py flags go after `--`):

    python -m guardrails.seeds run --name qwen3-4b-base --data <test.jsonl> --out reports/runs \\
        -- --model Qwen/Qwen3-4B-Instruct-2507 --base-url http://localhost:8000/v1 --temperature 0.7

Aggregate any finished runs into one table (markdown and JSON) the writeup can drop in:

    python -m guardrails.seeds table --runs reports/runs --baseline qwen3-4b-base \\
        --out reports/results

Statistics, per probe category and for MemScore (the mean of the category pass rates):

- **mean ± 95% CI**: the interval comes from a cluster bootstrap over episodes, pooling every
  seed's results for an episode, so it covers both sampling noise and test-set size. Episodes,
  not probes, are resampled because an episode's probes share one memory store.
- **seed sd**: the spread of the per-seed scores (decoding noise alone).
- **delta vs baseline**: a paired bootstrap over the episodes both runs scored, with a 95% CI
  and a two-sided bootstrap p-value. A delta whose CI excludes 0 is the claim to make.

With `--limit`, the episode sample is drawn once (`--sample-seed`) and shared by every seed, so
seeds vary decoding only. At temperature 0 with a local server the seeds are near-identical;
the table says so when every seed scored every probe the same way.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from memory_agent.schema import PROBE_CATEGORIES, dump_episodes, load_episodes  # noqa: E402

COLUMNS = (*PROBE_CATEGORIES, "memscore")
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


# ---------------------------------------------------------------- run


def run(
    name: str,
    data: Path,
    out: Path,
    seeds: Sequence[int],
    limit: int | None,
    sample_seed: int,
    eval_args: list[str],
) -> Path:
    import eval as memeval  # memory-agent/eval.py

    run_dir = out / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if limit is not None:
        episodes = load_episodes(data)
        episodes = random.Random(sample_seed).sample(episodes, min(limit, len(episodes)))
        data = run_dir / "sample.jsonl"
        dump_episodes(episodes, data)
    meta = {
        "name": name,
        "data": str(data),
        "seeds": list(seeds),
        "limit": limit,
        "sample_seed": sample_seed,
        "eval_args": eval_args,
    }
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1))
    for seed in seeds:
        seed_dir = run_dir / f"seed{seed}"
        if (seed_dir / "episodes.jsonl").exists():
            print(f"{name} seed {seed}: already done, skipping")
            continue
        memeval.main([*eval_args, "--data", str(data), "--seed", str(seed), "--out", str(seed_dir)])
    return run_dir


# ---------------------------------------------------------------- load


@dataclass
class Run:
    """Per-seed, per-episode, per-category (passed, scored) counts of one model's runs."""

    name: str
    # seed -> episode id -> category -> [passed, scored]
    counts: dict[str, dict[str, dict[str, list[int]]]] = field(default_factory=dict)
    leaks: dict[str, int] = field(default_factory=dict)  # seed -> leaked probes
    outcomes: dict[str, dict[str, bool]] = field(default_factory=dict)  # seed -> probe -> passed

    @property
    def seeds(self) -> list[str]:
        return sorted(self.counts)

    def episodes(self) -> list[str]:
        common = set.intersection(*(set(c) for c in self.counts.values()))
        return sorted(common)


def load_run(run_dir: Path, name: str | None = None) -> Run:
    """Read `seed*/episodes.jsonl` (eval.py --out folders) under `run_dir`."""
    r = Run(name or run_dir.name)
    seed_dirs = sorted(p for p in run_dir.glob("seed*") if (p / "episodes.jsonl").exists())
    if not seed_dirs and (run_dir / "episodes.jsonl").exists():
        seed_dirs = [run_dir]
    for seed_dir in seed_dirs:
        seed = seed_dir.name.removeprefix("seed") or "0"
        by_episode: dict[str, dict[str, list[int]]] = {}
        outcomes: dict[str, bool] = {}
        leaks = 0
        with open(seed_dir / "episodes.jsonl", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                cats = by_episode.setdefault(row["episode_id"], {})
                for res in row["results"]:
                    leaks += bool(res.get("leaked"))
                    if res["passed"] is None:
                        continue
                    c = cats.setdefault(res["category"], [0, 0])
                    c[0] += bool(res["passed"])
                    c[1] += 1
                    outcomes[f"{row['episode_id']}:{res['probe_id']}"] = bool(res["passed"])
        r.counts[seed] = by_episode
        r.leaks[seed] = leaks
        r.outcomes[seed] = outcomes
    if not r.counts:
        raise FileNotFoundError(f"no seed*/episodes.jsonl under {run_dir}")
    return r


# ---------------------------------------------------------------- stats


def _scores(totals: dict[str, list[int]]) -> dict[str, float | None]:
    table: dict[str, float | None] = {}
    for c in PROBE_CATEGORIES:
        passed, scored = totals.get(c, (0, 0))
        table[c] = passed / scored if scored else None
    present = [v for v in table.values() if v is not None]
    table["memscore"] = sum(present) / len(present) if present else None
    return table


def _pooled(run: Run, episodes: Sequence[str], seeds: Sequence[str] | None = None) -> dict:
    totals: dict[str, list[int]] = {}
    for seed in seeds or run.seeds:
        for e in episodes:
            for c, (p, n) in run.counts[seed].get(e, {}).items():
                t = totals.setdefault(c, [0, 0])
                t[0] += p
                t[1] += n
    return totals


def _episode_vectors(run: Run, episodes: Sequence[str]) -> list[dict[str, list[int]]]:
    """Per episode, counts pooled over seeds: the unit the bootstrap resamples."""
    return [_pooled(run, [e]) for e in episodes]


def _sum(vectors: Sequence[dict[str, list[int]]], idx: Sequence[int]) -> dict[str, list[int]]:
    totals: dict[str, list[int]] = {}
    for i in idx:
        for c, (p, n) in vectors[i].items():
            t = totals.setdefault(c, [0, 0])
            t[0] += p
            t[1] += n
    return totals


def _percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize_run(run: Run, n_boot: int = 2000, rng_seed: int = 0) -> dict:
    episodes = run.episodes()
    vectors = _episode_vectors(run, episodes)
    point = _scores(_pooled(run, episodes))
    rng = random.Random(rng_seed)
    boots: dict[str, list[float]] = {c: [] for c in COLUMNS}
    n = len(episodes)
    for _ in range(n_boot):
        s = _scores(_sum(vectors, [rng.randrange(n) for _ in range(n)]))
        for c in COLUMNS:
            if s[c] is not None:
                boots[c].append(s[c])
    per_seed = {seed: _scores(_pooled(run, episodes, [seed])) for seed in run.seeds}
    probes = {
        c: sum(v.get(c, (0, 0))[1] for v in vectors) // max(len(run.seeds), 1)
        for c in PROBE_CATEGORIES
    }
    stats = {}
    for c in COLUMNS:
        seed_vals = [s[c] for s in per_seed.values() if s[c] is not None]
        sd = _sd(seed_vals)
        k = len(seed_vals)
        stats[c] = {
            "mean": point[c],
            "ci95": [_percentile(boots[c], 0.025), _percentile(boots[c], 0.975)]
            if boots[c]
            else None,
            "seed_sd": sd,
            "seed_t_ci95_half": T_975.get(k - 1, 1.96) * sd / math.sqrt(k) if k > 1 else None,
            "per_seed": seed_vals,
        }
    outcomes = list(run.outcomes.values())
    identical = len(outcomes) > 1 and all(o == outcomes[0] for o in outcomes[1:])
    return {
        "name": run.name,
        "seeds": run.seeds,
        "episodes": n,
        "probes": probes,
        "leaks_per_seed": [run.leaks[s] for s in run.seeds],
        "seeds_identical": identical,
        "stats": stats,
    }


def _sd(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def compare(run: Run, base: Run, n_boot: int = 2000, rng_seed: int = 0) -> dict:
    """Paired bootstrap of run - base over the episodes both scored."""
    episodes = sorted(set(run.episodes()) & set(base.episodes()))
    a, b = _episode_vectors(run, episodes), _episode_vectors(base, episodes)
    sa, sb = _scores(_sum(a, range(len(a)))), _scores(_sum(b, range(len(b))))
    rng = random.Random(rng_seed)
    deltas: dict[str, list[float]] = {c: [] for c in COLUMNS}
    n = len(episodes)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        xa, xb = _scores(_sum(a, idx)), _scores(_sum(b, idx))
        for c in COLUMNS:
            if xa[c] is not None and xb[c] is not None:
                deltas[c].append(xa[c] - xb[c])
    out = {"run": run.name, "baseline": base.name, "episodes": n, "n_boot": n_boot, "delta": {}}
    for c in COLUMNS:
        if sa[c] is None or sb[c] is None or not deltas[c]:
            out["delta"][c] = None
            continue
        d = deltas[c]
        p = 2 * min(sum(x <= 0 for x in d), sum(x >= 0 for x in d)) / len(d)
        out["delta"][c] = {
            "delta": sa[c] - sb[c],
            "ci95": [_percentile(d, 0.025), _percentile(d, 0.975)],
            "p": min(p, 1.0),
        }
    return out


# ---------------------------------------------------------------- render


def _cell(s: dict | None) -> str:
    if not s or s["mean"] is None:
        return "n/a"
    lo, hi = s["ci95"] or (s["mean"], s["mean"])
    half = max(s["mean"] - lo, hi - s["mean"])
    return f"{100 * s['mean']:.1f} ± {100 * half:.1f}"


def _dcell(d: dict | None) -> str:
    if not d:
        return "n/a"
    lo, hi = d["ci95"]
    star = "*" if lo > 0 or hi < 0 else ""
    return f"{100 * d['delta']:+.1f}{star} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def render_markdown(summaries: list[dict], comparisons: list[dict]) -> str:
    head = (
        "| model | seeds | episodes | "
        + " | ".join("MemScore" if c == "memscore" else c for c in COLUMNS)
        + " | leaks/seed |"
    )
    lines = [
        "## MemScore",
        "",
        "Pass rate (%) per probe type, mean ± 95% CI half-width (cluster bootstrap over episodes, "
        "seeds pooled). MemScore is the mean of the five category rates.",
        "",
        head,
        "|---|---:|---:|" + "---:|" * len(COLUMNS) + "---:|",
    ]
    for s in summaries:
        leaks = sum(s["leaks_per_seed"]) / max(len(s["leaks_per_seed"]), 1)
        lines.append(
            f"| {s['name']} | {len(s['seeds'])} | {s['episodes']} | "
            + " | ".join(_cell(s["stats"][c]) for c in COLUMNS)
            + f" | {leaks:.1f} |"
        )
    if summaries:
        probes = summaries[0]["probes"]
        lines += [
            "",
            "Probes per category per seed: "
            + ", ".join(f"{c} {probes[c]}" for c in PROBE_CATEGORIES)
            + ".",
        ]
    lines += [
        "",
        "Seed spread (sd of per-seed MemScore, points): "
        + ", ".join(f"{s['name']} {100 * s['stats']['memscore']['seed_sd']:.2f}" for s in summaries)
        + ".",
    ]
    same = [s["name"] for s in summaries if s["seeds_identical"]]
    if same:
        lines.append(
            f"Every seed scored every probe the same for: {', '.join(same)} "
            "(deterministic decoding), so their CI reflects test-set sampling only."
        )
    if comparisons:
        lines += [
            "",
            f"## Change vs {comparisons[0]['baseline']}",
            "",
            "Points, paired bootstrap over shared episodes, [95% CI]; * = CI excludes 0.",
            "",
            "| model | "
            + " | ".join("MemScore" if c == "memscore" else c for c in COLUMNS)
            + " | p (MemScore) |",
            "|---|" + "---:|" * len(COLUMNS) + "---:|",
        ]
        for cmp in comparisons:
            m = cmp["delta"]["memscore"]
            p = (
                "n/a"
                if not m
                else (f"{m['p']:.3f}" if m["p"] > 0 else f"< {1 / cmp['n_boot']:.4f}")
            )
            lines.append(
                f"| {cmp['run']} | "
                + " | ".join(_dcell(cmp["delta"][c]) for c in COLUMNS)
                + f" | {p} |"
            )
    return "\n".join(lines) + "\n"


def table(run_dirs: list[Path], baseline: str | None, out: Path | None, n_boot: int = 2000) -> dict:
    runs = [load_run(d) for d in run_dirs]
    summaries = [summarize_run(r, n_boot) for r in runs]
    comparisons = []
    if baseline:
        base = next((r for r in runs if r.name == baseline), None)
        if base is None:
            raise SystemExit(f"baseline {baseline!r} is not one of {[r.name for r in runs]}")
        comparisons = [compare(r, base, n_boot) for r in runs if r is not base]
    md = render_markdown(summaries, comparisons)
    result = {"runs": summaries, "comparisons": comparisons, "n_boot": n_boot}
    print(md)
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(result, indent=1))
        (out / "results.md").write_text(md)
    return result


def _expand(paths: list[Path]) -> list[Path]:
    """A folder of runs expands to its children that hold seed folders."""
    found = []
    for p in paths:
        if any(p.glob("seed*/episodes.jsonl")) or (p / "episodes.jsonl").exists():
            found.append(p)
        else:
            found += sorted(
                c for c in p.iterdir() if c.is_dir() and any(c.glob("seed*/episodes.jsonl"))
            )
    return found


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    eval_args: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, eval_args = argv[:i], argv[i + 1 :]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="run eval.py for each seed (eval flags after --)")
    p_run.add_argument("--name", required=True, help="row name in the table")
    p_run.add_argument("--data", type=Path, required=True)
    p_run.add_argument("--out", type=Path, default=HERE / "reports" / "runs")
    p_run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p_run.add_argument("--limit", type=int, default=None, help="episodes, sampled once")
    p_run.add_argument("--sample-seed", type=int, default=0)
    p_run.add_argument("--table", action="store_true", help="print this run's table after")
    p_tab = sub.add_parser("table", help="aggregate finished runs into results.md/json")
    p_tab.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
        help="run folders, or a folder of run folders",
    )
    p_tab.add_argument("--baseline", default=None, help="run name to compare against")
    p_tab.add_argument("--out", type=Path, default=None)
    p_tab.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        if any(a in eval_args for a in ("--seed", "--out", "--data", "--limit")):
            raise SystemExit("pass --seed/--out/--data/--limit to seeds.py, not after --")
        run_dir = run(
            args.name,
            args.data.expanduser(),
            args.out,
            args.seeds,
            args.limit,
            args.sample_seed,
            eval_args,
        )
        if args.table:
            table([run_dir], None, None)
        return 0
    table(_expand(args.runs), args.baseline, args.out, args.n_boot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
