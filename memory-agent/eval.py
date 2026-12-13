"""MemScore eval: `python memory-agent/eval.py --model <id> --seed <n>`.

Streams each episode's sessions through the model with the memory tools, runs the probes and
scores them by code, and adds the memory funnel (`memory_agent.diagnostics`: was the answer
saved, searched, found) to the summary as `funnel`. Offline by default: the model is served
locally by vLLM (OpenAI-compatible, `--base-url`), and `--model heuristic` needs no model at all.
Prints MemScore per probe category with tokens read and tool calls per episode, and writes
per-episode results and trajectories.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from openai import APIError

import budget
from memory_agent import lookup, overabstain
from memory_agent.agents import (
    TEACHER_HINTS,
    HeuristicAgent,
    HintedAgent,
    OpenAIChatAgent,
    RateLimiter,
)
from memory_agent.diagnostics import summarize_funnel
from memory_agent.episode import PROMPT_VERSIONS, Agent, EpisodeRun, EpisodeStats, run_episode
from memory_agent.judge import ENDPOINTS as JUDGE_ENDPOINTS
from memory_agent.judge import DecisionJudge, Tally, prejudge
from memory_agent.judge import http_post as judge_http_post
from memory_agent.schema import PROBE_CATEGORIES, Episode, load_episodes
from memory_agent.scoring import EpisodeReward, ProbeResult, memscore

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "fixtures" / "episodes.jsonl"


def build_agent(args: argparse.Namespace) -> Agent:
    if args.model == "heuristic":
        return HeuristicAgent()
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    agent = OpenAIChatAgent(
        args.model,
        base_url=args.base_url,
        api_key=api_key,
        temperature=args.temperature,
        seed=None if args.no_api_seed else args.seed,
        max_tokens=args.max_tokens,
        meter=build_meter(args),
        reasoning=args.reasoning,
        reasoning_effort=args.reasoning_effort,
        rate_limiter=RateLimiter(args.max_rpm) if args.max_rpm else None,
    )
    if args.teacher_hint:
        return HintedAgent(agent, TEACHER_HINTS[args.teacher_hint])
    return agent


# Hosted gpt-oss-120b for teacher and data runs. Baseten is the backup when Nebius runs short
# (decided Dec 5). Prices are $ per 1M tokens as listed; cached input is billed at the
# full input rate here, which over-counts a little and keeps the guard on the safe side.
PROVIDERS = {
    "nebius": ("https://api.studio.nebius.com/v1/", "NEBIUS_API_KEY", 0.15, 0.60),
    "baseten": ("https://inference.baseten.co/v1", "BASETEN_API_KEY", 0.10, 0.50),
    # Mistral Large 3 (`mistral-large-2512`), Mistral's pricing page, Dec 6.
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", 0.50, 1.50),
}


def apply_provider(args: argparse.Namespace) -> None:
    """Fill --base-url, --api-key-env and prices from --provider; explicit flags win."""
    if not args.provider:
        return
    base_url, key_env, price_in, price_out = PROVIDERS[args.provider]
    args.base_url = base_url
    args.api_key_env = args.api_key_env or key_env
    args.price_in = price_in if args.price_in is None else args.price_in
    args.price_out = price_out if args.price_out is None else args.price_out


def run_row(run: EpisodeRun, judged: list[ProbeResult] | None = None) -> dict:
    """One line of `episodes.jsonl`."""
    return {
        "episode_id": run.episode_id,
        "agent": run.agent,
        "results": [asdict(r) for r in run.results],
        "judged_results": [asdict(r) for r in judged or []],
        "reward": {"objective": run.reward.objective, **run.reward.shaping},
        "stats": asdict(run.stats),
        "footprint": run.footprint,
        "final_store": run.final_store,
        "conversations": run.conversations,
    }


def run_from_row(row: dict) -> EpisodeRun:
    """Back from a `run_row` line (used by `--resume`)."""
    reward = dict(row["reward"])
    objective = reward.pop("objective")
    return EpisodeRun(
        episode_id=row["episode_id"],
        agent=row["agent"],
        results=[ProbeResult(**r) for r in row["results"]],
        reward=EpisodeReward(objective, reward),
        stats=EpisodeStats(**row["stats"]),
        footprint=row["footprint"],
        conversations=row["conversations"],
        final_store=row["final_store"],
    )


def run_identity(args: argparse.Namespace) -> dict:
    """What makes two runs the same run: a resume must match it, or it would mix results."""
    return {
        "model": args.model,
        "data": str(args.data),
        "seed": args.seed,
        "limit": args.limit,
        "base_url": args.base_url,
        "teacher_hint": args.teacher_hint,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        **({"lookup": args.lookup} if args.lookup != "original" else {}),
        **({"prompt": args.prompt} if args.prompt != "v1" else {}),
    }


def _finished_rows(path: Path) -> list[dict]:
    """Rows of a JSONL file; a last line cut short by a killed process is dropped."""
    if not path.exists():
        return []
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            print(f"resume: dropped a cut-off last line in {path.name}")
    return rows


def load_finished(out: Path) -> dict[str, EpisodeRun]:
    """Episodes a run in `out` already paid for: its partial.jsonl and, after a completed run,
    its episodes.jsonl (completion deletes partial.jsonl, so a resume must not rerun them)."""
    rows = _finished_rows(out / "episodes.jsonl") + _finished_rows(out / "partial.jsonl")
    return {row["episode_id"]: run_from_row(row) for row in rows}


def check_run_identity(out: Path, identity: dict, resume: bool, overwrite: bool) -> None:
    """Refuse to resume a different run, and to wipe paid episodes without --overwrite."""
    meta = out / "run.json"
    if resume and meta.exists():
        before = json.loads(meta.read_text())
        changed = {k: (before.get(k), v) for k, v in identity.items() if before.get(k) != v}
        if changed:
            raise SystemExit(f"--resume: {out} holds a different run: {changed}")
    if not resume and not overwrite and load_finished(out):
        raise SystemExit(
            f"{out} already holds finished episodes: pass --resume to keep them, or --overwrite"
        )
    meta.write_text(json.dumps(identity, indent=1))


def build_meter(args: argparse.Namespace) -> budget.SpendMeter | None:
    """Every paid endpoint is metered and guarded; a local vLLM server is not."""
    provider = args.budget_provider or budget.provider_for_url(args.base_url)
    if provider is None:
        return None
    if args.price_in is None or args.price_out is None:
        raise SystemExit(
            f"{args.base_url} bills {provider}: pass --price-in and --price-out ($ per 1M tokens) "
            "so spend is logged and guarded (see budget.py)"
        )
    if args.out is None:
        raise SystemExit(f"{provider} bills this run: pass --out, so every paid episode is kept")
    return budget.SpendMeter(
        provider, args.price_in, args.price_out, purpose=args.purpose, run_cap=args.max_spend
    )


def build_judge(args: argparse.Namespace) -> DecisionJudge:
    """The judge on the sponsor's decision-model endpoint, metered under the `judge` earmark."""
    base_url, _, _, key_env = JUDGE_ENDPOINTS[args.judge]
    provider = budget.provider_for_url(base_url)
    if args.judge == "openai" and (args.judge_price_in is None or args.judge_price_out is None):
        raise SystemExit("--judge openai: pass --judge-price-in and --judge-price-out ($ per 1M)")
    if args.no_ledger:  # someone else's key and account: count spend, guard nothing
        meter = Tally(args.judge_price_in or 0.0, args.judge_price_out or 0.0)
    else:
        meter = budget.SpendMeter(
            provider, args.judge_price_in or 0.0, args.judge_price_out or 0.0, purpose="judge"
        )
    post = judge_http_post(base_url, os.environ[key_env])
    return DecisionJudge(args.judge, post, model=args.judge_model, meter=meter)


def judge_runs(
    judge: DecisionJudge, runs: list[EpisodeRun], episodes: dict[str, Episode], workers: int = 1
) -> dict[str, list[ProbeResult]]:
    """Each run's results with its judge-only probes judged (code-scored ones unchanged)."""

    def one(run: EpisodeRun) -> list[ProbeResult]:
        probes = {p.id: p for p in episodes[run.episode_id].probes}
        replies = run.conversations[len(run.conversations) - len(run.results) :]
        out = []
        for result, messages in zip(run.results, replies, strict=True):
            probe = probes[result.probe_id]
            if result.passed is None and probe.check.reference_answer:
                reply = next(
                    (
                        m.get("content") or ""
                        for m in reversed(messages)
                        if m["role"] == "assistant"
                    ),
                    "",
                )
                # Same gate as the RL reward: code checks first, then the judge reads FINAL only.
                failed, final_text = prejudge(probe, reply)
                if failed:
                    result = replace(result, passed=False, detail=failed)
                else:
                    reference = probe.check.reference_answer
                    result = judge.judge(result, probe.question, reference, final_text)
            out.append(result)
        return out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip((r.episode_id for r in runs), pool.map(one, runs), strict=True))


def judge_summary(
    runs: list[EpisodeRun], judged: dict[str, list[ProbeResult]], backend: str
) -> dict:
    """Judged probes on their own, and MemScore with them added; the code-scored one is kept."""
    code_only = {
        (run.episode_id, r.probe_id) for run in runs for r in run.results if r.passed is not None
    }
    all_judged = [r for results in judged.values() for r in results]
    newly = [
        r
        for eid, results in judged.items()
        for r in results
        if (eid, r.probe_id) not in code_only and r.passed is not None
    ]
    unjudged = sum(r.passed is None for r in all_judged)
    return {
        "backend": backend,
        "judged_probes": len(newly),
        "judged_pass_rate": sum(r.passed for r in newly) / len(newly) if newly else None,
        "unjudged_probes": unjudged,
        "with_judge": memscore(all_judged),
    }


def summarize(runs: list[EpisodeRun]) -> dict:
    results = [r for run in runs for r in run.results]
    n = max(len(runs), 1)
    return {
        "episodes": len(runs),
        "probes": len(results),
        **memscore(results),
        "leaks": sum(r.leaked for r in results),
        "reason_correct": sum(r.reason_correct for r in results),
        "mean_reward": sum(run.reward.total for run in runs) / n,
        "tokens_read_per_episode": sum(run.stats.tokens_read for run in runs) / n,
        "api_prompt_tokens_per_episode": sum(run.stats.api_prompt_tokens for run in runs) / n,
        "tool_calls_per_episode": sum(run.stats.tool_calls for run in runs) / n,
        "tool_errors_per_episode": sum(run.stats.tool_errors for run in runs) / n,
        "whole_history_tokens_per_episode": sum(
            run.stats.whole_history_tokens * len(run.results) for run in runs
        )
        / n,
        "notes_per_episode": sum(run.footprint["notes"] for run in runs) / n,
    }


def print_table(summary: dict, model: str, seed: int) -> None:
    def pct(value: float | None) -> str:
        return "  n/a" if value is None else f"{100 * value:5.1f}"

    print(f"model={model} seed={seed} episodes={summary['episodes']} probes={summary['probes']}")
    for category in (*PROBE_CATEGORIES, "memscore"):
        print(f"  {category:<10} {pct(summary[category])}")
    print(
        f"  leaks={summary['leaks']}  tokens_read/ep={summary['tokens_read_per_episode']:.0f}  "
        f"tool_calls/ep={summary['tool_calls_per_episode']:.1f}  "
        f"whole_history_tokens/ep={summary['whole_history_tokens_per_episode']:.0f}"
    )


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="served model id, or 'heuristic'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="episodes JSONL")
    parser.add_argument("--limit", type=int, default=None, help="episodes to sample (seeded)")
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default=None,
        help="hosted endpoint preset (base URL, key variable, prices); overrides --base-url",
    )
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key-env", default=None, help="env var holding the API key")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--no-api-seed",
        action="store_true",
        help="don't send the seed to the API (Mistral rejects it); --seed still picks episodes",
    )
    parser.add_argument(
        "--reasoning",
        action="store_true",
        help="OpenAI reasoning model: no temperature; --max-tokens covers reasoning and reply",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="OpenAI reasoning_effort to send (e.g. none); GPT-6 Luna needs none with tools",
    )
    parser.add_argument("--price-in", type=float, default=None, help="$ per 1M prompt tokens")
    parser.add_argument("--price-out", type=float, default=None, help="$ per 1M output tokens")
    parser.add_argument(
        "--budget-provider", default=None, help="sponsor this endpoint bills, if not inferred"
    )
    parser.add_argument(
        "--max-spend",
        type=float,
        default=None,
        help="$ this run may spend on the model under test; it stops cleanly there (--resume)",
    )
    parser.add_argument(
        "--purpose",
        choices=budget.PURPOSES,
        default="baseline",
        help="budget earmark this run spends (see budget.py)",
    )
    parser.add_argument("--workers", type=int, default=1, help="episodes run in parallel")
    parser.add_argument(
        "--max-rpm", type=float, default=None, help="model requests per minute, over all workers"
    )
    parser.add_argument(
        "--judge",
        choices=sorted(JUDGE_ENDPOINTS),
        default=None,
        help="judge the judge-only probes on this sponsor's decision-model endpoint",
    )
    parser.add_argument("--judge-model", default=None, help="decision model (default per backend)")
    parser.add_argument("--judge-price-in", type=float, default=None, help="$ per 1M input tokens")
    parser.add_argument(
        "--judge-price-out", type=float, default=None, help="$ per 1M output tokens"
    )
    parser.add_argument(
        "--teacher-hint",
        choices=sorted(TEACHER_HINTS),
        default=None,
        help="teacher runs only: hint the model sees; saved trajectories keep the plain prompt",
    )
    parser.add_argument(
        "--lookup",
        default="original",
        choices=list(lookup.VARIANTS),
        help="memory_search internals; the main table uses 'original'",
    )
    parser.add_argument(
        "--prompt",
        choices=list(PROMPT_VERSIONS),
        default="v1",
        help="system prompt version (episode.SYSTEM_PROMPTS); v1 is every pre-L15 number",
    )
    parser.add_argument(
        "--no-ledger",
        action="store_true",
        help="skip budget.py's spend ledger and guard for the judge (a judge key that is not "
        "ours); token use and cost are still counted and printed",
    )
    parser.add_argument("--out", type=Path, default=None, help="folder for results")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the episodes already in --out (partial.jsonl or episodes.jsonl), run the rest",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="start --out afresh, discarding the episodes already there",
    )
    args = parser.parse_args(argv)
    apply_provider(args)
    if args.resume and not args.out:
        raise SystemExit("--resume needs --out")
    if args.teacher_hint and args.purpose != "teacher":
        raise SystemExit("--teacher-hint is for teacher runs (--purpose teacher): a hinted score")

    episodes = load_episodes(args.data)
    if args.limit is not None:
        episodes = random.Random(args.seed).sample(episodes, min(args.limit, len(episodes)))
    agent = build_agent(args)
    lookup_cfg = lookup.get(args.lookup)
    if lookup_cfg.embed:
        from memory_agent.lookup_embed import build_embedder  # noqa: PLC0415 (optional extra)

        lookup.set_embedder(build_embedder())

    # Each finished episode goes to partial.jsonl at once, so a killed run keeps what it paid for.
    done: dict[str, EpisodeRun] = {}
    partial = args.out / "partial.jsonl" if args.out else None
    if partial:
        args.out.mkdir(parents=True, exist_ok=True)
        check_run_identity(args.out, run_identity(args), args.resume, args.overwrite)
        if args.resume:
            done = load_finished(args.out)
            print(f"resume: {len(done)} episodes already done")
        # One clean copy of what is kept (written aside, then swapped in, so a kill here loses
        # nothing); a completed run's episodes.jsonl is folded in and rewritten at the end.
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(run_row(r), ensure_ascii=False) + "\n" for r in done.values())
        )
        tmp.replace(partial)
        if not args.resume:
            (args.out / "episodes.jsonl").unlink(missing_ok=True)
    lock = threading.Lock()

    def run(episode: Episode) -> EpisodeRun | None:
        if episode.id in done:
            return done[episode.id]
        try:
            result = run_episode(agent, episode, lookup=lookup_cfg, prompt=args.prompt)
        except (budget.BudgetExceeded, APIError) as error:  # guard stop, or API down past retries
            print(f"skipped {episode.id}: {type(error).__name__}: {error}")
            return None
        if partial:
            line = json.dumps(run_row(result), ensure_ascii=False) + "\n"
            with lock, open(partial, "a", encoding="utf-8") as f:
                f.write(line)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        finished = list(pool.map(run, episodes))
    runs = [r for r in finished if r is not None]
    if len(runs) < len(episodes):  # report what finished; the skipped ids are printed above
        print(f"incomplete run: {len(runs)} of {len(episodes)} episodes scored")
    summary = summarize(runs)
    if args.teacher_hint:
        summary["teacher_hint"] = args.teacher_hint
    summary["lookup"] = args.lookup  # which memory_search every number here came from
    summary["prompt"] = args.prompt  # which system prompt (episode.SYSTEM_PROMPTS)
    judged: dict[str, list[ProbeResult]] = {}
    if args.judge:
        judge = build_judge(args)
        judged = judge_runs(judge, runs, {e.id: e for e in episodes}, args.workers)
        summary["judge"] = judge_summary(runs, judged, args.judge)
        summary["judge"]["model"] = judge.model
        summary["judge"]["usage"] = dict(judge.usage)
        if not judge.usage["cost"] and judge.meter is not None:  # no reported charge: priced
            summary["judge"]["usage"]["cost"] = getattr(judge.meter, "run_spent", None) or getattr(
                judge.meter, "spent", 0.0
            )
        # Judged probes count in the headline; the code-only score stays for old baselines.
        summary["memscore_code"] = summary["memscore"]
        summary.update(summary["judge"]["with_judge"])
    rows = [run_row(run, judged.get(run.episode_id)) for run in runs]
    # Where the memory pipeline loses answers (saved, searched, found, passed); no model call.
    summary["funnel"] = summarize_funnel(rows, {e.id: e for e in episodes})
    # Issue #75: abstaining when the search had returned the answer (memory_agent.overabstain).
    summary["found_abstain"] = overabstain.from_runs({e.id: e for e in episodes}, rows)
    print_table(summary, args.model, args.seed)
    if "judge" in summary:
        j = summary["judge"]
        rate = "n/a" if j["judged_pass_rate"] is None else f"{100 * j['judged_pass_rate']:.1f}"
        code = summary["memscore_code"]
        print(
            f"  judge ({j['backend']}): {j['judged_probes']} probes judged, pass {rate}, "
            f"{j['unjudged_probes']} unanswered; memscore above includes them, code-only "
            f"memscore {'n/a' if code is None else f'{100 * code:.1f}'}"
        )
        u = j["usage"]
        print(
            f"  judge use: {u['calls']} calls, {u['input_tokens']} input + {u['output_tokens']} "
            f"output tokens, ${u['cost']:.4f}"
        )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
        with open(args.out / "episodes.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if partial and len(runs) == len(episodes):
            partial.unlink(missing_ok=True)  # complete: episodes.jsonl has every episode
    return summary


if __name__ == "__main__":
    main()
