"""SFT v3 teacher re-roll on lookup v2: `python -m sft.v3.teacher_rollout plan|run|spend`.

Reruns the SFT v2 teacher setup with lookup v2 and prompt v2, plus stages that
raise the yield. Every stage is one `eval.py --purpose teacher` run, written per
episode with `--resume`, so a stop or a kill keeps what finished:

- `pilot`: 20 train episodes (seed 7), unhinted: measures $/episode before anything bigger runs.
- `unhinted`: the same 1,000 train episodes as v2's `oss120-s2` (seed 2, `--limit 1000`).
- `hinted`: the other 1,004 (`train_rest.jsonl`, seed 4), teacher-only hint `proactive+lookup`.
- `second`: a second sample of all 2,004 at temperature 0.7 (seed 5, hinted), for best-of-2.
- `targeted`: one more sample (seed 6, temperature 0.7, hinted) of the train episodes that hold
  update chains (ConvoMem changing_facts items with 3+ evidence turns) and of
  the episodes where an earlier stage abstained or failed after a `memory_search` miss.

The split the user chose on Dec 6 uses these instead, one out-root per provider:

- `hard` (Mistral Large 3): the 665 hard train episodes, i.e. update chains plus the episodes where
  v2's gpt-oss runs (`--evidence-runs`) failed or abstained after a miss. Hinted, temperature 0.
- `base-unhinted` / `base-hinted` (Nebius gpt-oss-120b): the other 1,339, with v2's seeds and hint
  split (unhinted for the episodes of v2's seed-2 sample, hinted for the rest).
- `second-hard` (Nebius): a second sample of the hard episodes for best-of-2 with Mistral, those
  whose `hard` run fell short of objective 1.0 first. It fills what is left of `--cap` and stops there.

Spend: a stage's `--max-spend` is what is left of `--cap` over every stage so far, read from the
budget ledger (the rows eval.py writes per call, purpose `teacher`), so the cap holds across
resumes and stages. `run` refuses a stage whose projection (pilot $/episode x episodes) crosses
what is left; it never shrinks a stage to fit.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import budget  # noqa: E402

TEACHER = "openai/gpt-oss-120b"
# The teacher model at each provider (Mistral Large 3; `mistral-large-latest` is Large 4).
TEACHERS = {"nebius": TEACHER, "baseten": TEACHER, "mistral": "mistral-large-2512"}
LOOKUP = "v2"  # every L15 stage: lookup v2
PROMPT = "v2"  # and system prompt v2
STAGES = ("pilot", "unhinted", "hinted", "second", "targeted",
          "hard", "base-unhinted", "base-hinted", "second-hard",
          *(f"hard-r{k}" for k in range(3, 11)))  # fmt: skip
HARD_ROUNDS = {f"hard-r{k}": k + 4 for k in range(3, 11)}  # stage -> seed (7..14)
STAGES = (*STAGES, "base-retry")
FILL = {"second-hard", *HARD_ROUNDS, "base-retry"}  # stages that run until the cap instead of refusing past it
MIN_CHAIN_EVIDENCE = 3  # "several updates to one fact": ConvoMem changing_facts, 3+ evidence turns
MISS = "No matching notes."


@dataclass
class Stage:
    name: str
    data: Path
    seed: int
    limit: int | None = None
    hint: str | None = None
    temperature: float = 0.0
    episodes: int = 0
    extra: list[str] = field(default_factory=list)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sampled(episodes: list[dict], limit: int, seed: int) -> list[dict]:
    """The episodes `eval.py --limit N --seed S` runs (same call, same order of the file)."""
    return random.Random(seed).sample(episodes, min(limit, len(episodes)))


def chain_evidence(episode: dict) -> int:
    """Evidence turns of a ConvoMem changing_facts item (`.../5_evidence/...`), else 0."""
    if episode.get("convomem_category") != "changing_facts":
        return 0
    best = 0
    for item in (episode.get("source") or {}).get("convomem_items", []):
        m = re.search(r"/(\d+)_evidence/", item)
        best = max(best, int(m.group(1))) if m else best
    return best


def is_update_chain(episode: dict) -> bool:
    """Several updates to one fact (a single N5 correction, in most episodes, does not count)."""
    return chain_evidence(episode) >= MIN_CHAIN_EVIDENCE


def missed_then_gave_up(run: dict) -> bool:
    """A probe that failed or abstained in a conversation where a memory_search came back empty."""
    results = run.get("results", [])
    first = len(run["conversations"]) - len(results)
    for i, result in enumerate(results):
        if result.get("passed") is True:
            continue
        convo = run["conversations"][first + i]
        tools = [m.get("content") or "" for m in convo if m.get("role") == "tool"]
        if any(t.startswith(MISS) for t in tools):
            return True
    return False


def targeted_ids(train: list[dict], runs: list[dict]) -> list[str]:
    """Train episode ids for the targeted stage, in train-file order."""
    ids = {e["id"] for e in train if is_update_chain(e)}
    ids |= {r["episode_id"] for r in runs if missed_then_gave_up(r)}
    return [e["id"] for e in train if e["id"] in ids]


def hard_ids(train: list[dict], evidence: list[dict]) -> set[str]:
    """Update chains plus the episodes `evidence` runs failed or abstained on after a miss."""
    ids = {e["id"] for e in train if is_update_chain(e)}
    return ids | {r["episode_id"] for r in evidence if missed_then_gave_up(r)}


def frozen(path: Path, make) -> list[dict]:  # noqa: ANN001
    """A stage's data file, written once: a resume or a later stage sees the same episodes."""
    if path.exists():
        return read_jsonl(path)
    rows = make()
    write_jsonl(path, rows)
    return rows


def second_hard_order(hard: list[dict], hard_runs: list[dict], seed: int) -> list[dict]:
    """Hard episodes whose `hard` run is below objective 1.0 first (or not run yet), then the rest,
    each group shuffled with `seed`, so a cap that stops the stage early spends on the weakest."""
    score = {r["episode_id"]: r["reward"]["objective"] for r in hard_runs}
    rng = random.Random(seed)
    weak = [e for e in hard if score.get(e["id"], 0.0) < 1.0]
    good = [e for e in hard if score.get(e["id"], 0.0) >= 1.0]
    rng.shuffle(weak)
    rng.shuffle(good)
    return weak + good


def stage_runs(out_root: Path, name: str) -> list[dict]:
    folder = out_root / name
    for f in ("episodes.jsonl", "partial.jsonl"):
        if (folder / f).exists():
            return read_jsonl(folder / f)
    return []


def prepare(
    train_path: Path, out_root: Path, evidence: list[Path] | None = None,
    hard_root: Path | None = None,
) -> dict[str, Stage]:  # fmt: skip
    """Write the stage data files (train_rest, targeted, hard, base, second-hard); every stage."""
    train = read_jsonl(train_path)
    first = {e["id"] for e in sampled(train, 1000, 2)}
    rest = [e for e in train if e["id"] not in first]
    write_jsonl(out_root / "data" / "train_rest.jsonl", rest)
    stages = {
        "pilot": Stage("pilot", train_path, 7, limit=20, episodes=min(20, len(train))),
        "unhinted": Stage("unhinted", train_path, 2, limit=1000, episodes=len(first)),
        "hinted": Stage(
            "hinted", out_root / "data" / "train_rest.jsonl", 4, hint="proactive+lookup",
            episodes=len(rest),
        ),
        "second": Stage(
            "second", train_path, 5, hint="proactive+lookup", temperature=0.7, episodes=len(train)
        ),
    }  # fmt: skip
    path = out_root / "data" / "targeted.jsonl"
    if (out_root / "targeted").exists() and path.exists():
        targeted = read_jsonl(path)  # frozen once its run started, so a resume runs the same set
    else:
        earlier = [r for s in ("unhinted", "hinted", "second") for r in stage_runs(out_root, s)]
        ids = set(targeted_ids(train, earlier))
        targeted = [e for e in train if e["id"] in ids]
        write_jsonl(path, targeted)
    stages["targeted"] = Stage(
        "targeted", path, 6, hint="proactive+lookup",
        temperature=0.7, episodes=len(targeted),
    )  # fmt: skip
    if evidence:
        data = out_root / "data"
        ev_runs = [r for p in evidence for r in read_jsonl(p)]
        hard_set = hard_ids(train, ev_runs)
        hard = frozen(data / "hard.jsonl", lambda: [e for e in train if e["id"] in hard_set])
        hard_set = {e["id"] for e in hard}
        base_u = frozen(data / "base_unhinted.jsonl",
                        lambda: [e for e in train if e["id"] in first and e["id"] not in hard_set])
        base_h = frozen(data / "base_hinted.jsonl",
                        lambda: [e for e in rest if e["id"] not in hard_set])  # fmt: skip
        stages["hard"] = Stage("hard", data / "hard.jsonl", 6, hint="proactive+lookup",
                               episodes=len(hard))  # fmt: skip
        stages["base-unhinted"] = Stage("base-unhinted", data / "base_unhinted.jsonl", 2,
                                        episodes=len(base_u))  # fmt: skip
        stages["base-hinted"] = Stage("base-hinted", data / "base_hinted.jsonl", 4,
                                      hint="proactive+lookup", episodes=len(base_h))  # fmt: skip
        path = data / "second_hard.jsonl"
        if not (out_root / "second-hard").exists() or not path.exists():
            hard_runs = stage_runs(hard_root, "hard") if hard_root else []
            write_jsonl(path, second_hard_order(hard, hard_runs, 5))
        stages["second-hard"] = Stage("second-hard", path, 5, hint="proactive+lookup",
                                      temperature=0.7, episodes=len(hard))  # fmt: skip
        # More rounds while the cap lasts (user, Dec 6: no Nebius margin left): each over the hard
        # episodes with no objective-1.0 run yet, in any earlier hard stage of either teacher.
        earlier = ["second-hard"]
        for name, seed in HARD_ROUNDS.items():
            path = data / f"{name.replace('-', '_')}.jsonl"
            if not (out_root / name).exists() or not path.exists():
                runs = (stage_runs(hard_root, "hard") if hard_root else []) + [
                    r for st in earlier for r in stage_runs(out_root, st)
                ]
                best: dict[str, float] = {}
                for r in runs:
                    best[r["episode_id"]] = max(best.get(r["episode_id"], 0.0),
                                                r["reward"]["objective"])  # fmt: skip
                open_ = [e for e in hard if best.get(e["id"], 0.0) < 1.0]
                random.Random(seed).shuffle(open_)
                write_jsonl(path, open_)
            n = len(read_jsonl(path))
            stages[name] = Stage(name, path, seed, hint="proactive+lookup", temperature=0.7,
                                 episodes=n)  # fmt: skip
            earlier.append(name)
        # Second tries on base episodes below objective 1.0, lowest first (user, Dec 7 6:21 AM PT).
        path = data / "base_retry.jsonl"
        if not (out_root / "base-retry").exists() or not path.exists():
            score = {r["episode_id"]: r["reward"]["objective"]
                     for st in ("base-unhinted", "base-hinted") for r in stage_runs(out_root, st)}
            todo = [e for e in base_u + base_h if score.get(e["id"], 0.0) < 1.0]
            random.Random(15).shuffle(todo)  # ties in a fixed, seeded order
            todo.sort(key=lambda e: score.get(e["id"], 0.0))
            write_jsonl(path, todo)
        stages["base-retry"] = Stage("base-retry", path, 15, hint="proactive+lookup",
                                     temperature=0.7, episodes=len(read_jsonl(path)))  # fmt: skip
    return stages


# Requests per minute each provider takes (Baseten: 15 on this account).
# Mistral: 30 a minute (response headers, Dec 6).
MAX_RPM = {"baseten": 14, "nebius": None, "mistral": 28}
NO_API_SEED = {"mistral"}  # Mistral rejects `seed`; --seed still picks and orders the episodes


def command(stage: Stage, out_root: Path, provider: str, max_spend: float, workers: int) -> list:
    cmd = [
        sys.executable, "-u", str(AGENT_DIR / "eval.py"),
        "--data", str(stage.data), "--seed", str(stage.seed), "--workers", str(workers),
        "--model", TEACHERS[provider], "--provider", provider, "--purpose", "teacher",
        "--lookup", LOOKUP, "--prompt", PROMPT, "--temperature", str(stage.temperature),
        "--max-spend", f"{max_spend:.2f}", "--out", str(out_root / stage.name), "--resume",
    ]  # fmt: skip
    if stage.limit is not None:
        cmd += ["--limit", str(stage.limit)]
    if MAX_RPM.get(provider):
        cmd += ["--max-rpm", str(MAX_RPM[provider])]
    if stage.hint:
        cmd += ["--teacher-hint", stage.hint]
    if provider in NO_API_SEED:
        cmd += ["--no-api-seed"]
    return cmd + stage.extra


def spent(provider: str, out_root: Path) -> float:
    """Teacher spend at `provider` since this re-roll started (the baseline in out_root/state)."""
    state = out_root / "state.json"
    now = budget.ledger_spend(provider, "teacher")
    if not state.exists():
        out_root.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"provider": provider, "ledger_baseline": now}))
        return 0.0
    base = json.loads(state.read_text())
    if base["provider"] != provider:
        raise SystemExit(f"{out_root} started on {base['provider']}, not {provider}")
    return now - base["ledger_baseline"]


def per_episode(out_root: Path, provider: str, rate: float | None = None) -> float | None:
    """Measured $/episode from this out-root's finished runs (any stage) at the provider's prices;
    `rate` ($/episode, e.g. from the console) until there are any."""
    runs = [r for s in STAGES for r in stage_runs(out_root, s)]
    if not runs:
        return rate
    import eval as ev  # noqa: PLC0415

    _, _, price_in, price_out = ev.PROVIDERS[provider]
    cost = sum(
        (r["stats"].get("api_prompt_tokens") or r["stats"]["tokens_read"]) * price_in
        + r["stats"]["completion_tokens"] * price_out
        for r in runs
    ) / 1e6
    return cost / len(runs)


def projection(args: argparse.Namespace, name: str) -> tuple[Stage, float | None]:
    """The stage as it stands now, and its projected $ from the pilot's measured rate."""
    stage = prepare(args.train, args.out_root, args.evidence_runs, args.hard_root)[name]
    rate = per_episode(args.out_root, args.provider, args.rate)
    return stage, None if rate is None else rate * stage.episodes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("plan", "run", "spend"))
    ap.add_argument("--train", type=Path, required=True, help="memops episodes_train.jsonl")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--provider", choices=sorted(TEACHERS), default="baseten")
    ap.add_argument("--evidence-runs", type=Path, nargs="+", default=None,
                    help="v2's teacher episodes.jsonl: picks the hard episodes")
    ap.add_argument("--hard-root", type=Path, default=None,
                    help="out-root of the `hard` stage, to order `second-hard` weakest first")
    ap.add_argument("--rate", type=float, default=None,
                    help="$/episode to project from until this out-root has finished runs")
    ap.add_argument("--cap", type=float, required=True, help="$ for every stage together")
    ap.add_argument("--margin", type=float, default=0.0, help="$ kept back from the last stage")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=["pilot"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    used = spent(args.provider, args.out_root)
    if args.action == "spend":
        print(f"{args.provider} teacher spend since start: ${used:.2f} of ${args.cap:.2f}")
        return 0
    print(f"spent ${used:.2f}; ${args.cap - used:.2f} left of the ${args.cap:.2f} cap")
    for name in args.stages:
        stage, projected = projection(args, name)
        room = args.cap - spent(args.provider, args.out_root) - args.margin
        proj = "unknown (no pilot yet)" if projected is None else f"${projected:.2f}"
        print(f"{name}: {stage.episodes} episodes, projected {proj}, ${room:.2f} room")
        if name != "pilot" and projected is None:
            print("run the pilot stage first: nothing to project from", file=sys.stderr)
            return 1
        if name in FILL:
            if stage.episodes == 0 or room <= 0.05:
                print(f"{name}: nothing to run (no episodes or no room); done")
                continue
            print(f"{name}: fills ${room:.2f}, about {room / (projected / stage.episodes):.0f} "
                  "episodes, then stops at the cap")  # fmt: skip
        elif name != "pilot" and projected > room:
            print(f"{name}: projected ${projected:.2f} > ${room:.2f}; stopping, nothing shrunk",
                  file=sys.stderr)  # fmt: skip
            return 1
        cmd = command(stage, args.out_root, args.provider, room, args.workers)
        print(shlex.join(cmd))
        if args.action == "run":
            code = subprocess.run(cmd, cwd=AGENT_DIR).returncode
            if code != 0:
                print(f"{name} exited {code}; rerun the same command to resume", file=sys.stderr)
                return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
