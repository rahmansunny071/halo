"""The one result block `run_eval.sh` prints, and its JSON: `python -m memory_agent.result_block`.

Reads eval.py's `summary.json` and prints MemScore (judged and code-only), each probe category,
tokens and minutes; writes the same numbers as JSON next to the summary, outside the repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memory_agent.schema import PROBE_CATEGORIES


def _pct(value: float | None) -> float | None:
    return None if value is None else round(100 * value, 1)


def build_result(summary: dict, model: str, seed: int, minutes: float, judge_mode: str) -> dict:
    """The headline numbers of one eval run, in percent."""
    judge = summary.get("judge")
    code = summary["memscore_code"] if judge else summary["memscore"]
    return {
        "model": model,
        "seed": seed,
        "judge_mode": judge_mode,
        "judge": None if judge is None else {"model": judge.get("model"), **judge["usage"]},
        "memscore_judged": _pct(summary["memscore"]) if judge else None,
        "memscore_code": _pct(code),
        # with the judge on, categories include the judged probes; off, code-scored ones only
        "categories": {c: _pct(summary.get(c)) for c in PROBE_CATEGORIES},
        "episodes": summary["episodes"],
        "probes": summary["probes"],
        "tokens_read_per_episode": round(summary["tokens_read_per_episode"]),
        "api_prompt_tokens_per_episode": round(summary.get("api_prompt_tokens_per_episode", 0)),
        "minutes": round(minutes, 1),
        "lookup": summary.get("lookup"),
        "prompt": summary.get("prompt"),
    }


def render(result: dict) -> str:
    def num(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1f}"

    judged = (
        num(result["memscore_judged"])
        if result["judge"]
        else "n/a (judge off: code-only probes; judge-only probes count as failed)"
    )
    lines = [
        "=" * 72,
        f"MemScore result  model={result['model']}  seed={result['seed']}",
        f"  setting           lookup {result['lookup']}, prompt {result['prompt']}",
        f"  MemScore judged   {judged}",
        f"  MemScore code     {num(result['memscore_code'])}",
        "  categories        "
        + "  ".join(f"{c} {num(v)}" for c, v in result["categories"].items()),
        f"  episodes/probes   {result['episodes']} / {result['probes']}",
        f"  tokens/episode    {result['tokens_read_per_episode']} read by the agent, "
        f"{result['api_prompt_tokens_per_episode']} prompt tokens sent",
    ]
    if result["judge"]:
        j = result["judge"]
        lines.append(
            f"  judge             {j['model']}: {j['calls']} calls, {j['input_tokens']} in + "
            f"{j['output_tokens']} out tokens, ${j['cost']:.4f}"
        )
    lines += [f"  minutes           {result['minutes']}", "=" * 72]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, required=True, help="eval.py's summary.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--judge-mode", required=True)
    parser.add_argument("--json", type=Path, required=True, help="where the result JSON goes")
    args = parser.parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    result = build_result(summary, args.model, args.seed, args.minutes, args.judge_mode)
    print(render(result))
    args.json.write_text(json.dumps(result, indent=1))
    print(f"result JSON: {args.json}")
    return result


if __name__ == "__main__":
    main()
