"""IFEval regression check: does memory training cost general instruction following?

Runs Google's IFEval (541 prompts, verifiable instructions) through lm-evaluation-harness for
the base model and the trained candidate, pairs the two by prompt, and fails when the candidate
drops more than `--tolerance` points of prompt-level strict accuracy.

Three ways to run it, all writing lm-eval output folders `base/` and `candidate/` under `--out`:

    # 1. Any OpenAI-compatible server (mlx_lm.server or llama.cpp on the Mac, vLLM anywhere).
    python -m guardrails.ifeval run --backend openai --out reports/ifeval \\
        --base Qwen3-4B-Instruct-2507 --base-url http://localhost:8080/v1 \\
        --candidate memory-agent-4b --candidate-url http://localhost:8081/v1

    # 2. Locally through transformers (CUDA or Apple MPS; slow on a laptop, fine overnight).
    python -m guardrails.ifeval run --backend hf --device mps --out reports/ifeval \\
        --base Qwen/Qwen3-4B-Instruct-2507 --candidate <adapter repo or path> --lora

    # 3. On HF Jobs with vLLM (a10g-small, about $1/h; both models take well under an hour).
    #    Prints the job command; add --launch to check budget.py's guard and submit it.
    python -m guardrails.ifeval hf-job --base Qwen/Qwen3-4B-Instruct-2507 \\
        --candidate <user>/memory-agent-4b-lora --lora --results-repo <user>/memory-agent-evals

    # Then, wherever the outputs landed (hf download <results-repo> --repo-type dataset):
    python -m guardrails.ifeval compare --out reports/ifeval

`run` calls `compare` at the end. Use `--limit 20` for a smoke run. lm-eval is not a project
dependency: `uv pip install "lm-eval[ifeval]"` (plus `[hf]` or `[vllm]` for those backends).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

METRICS = (
    "prompt_level_strict_acc",
    "inst_level_strict_acc",
    "prompt_level_loose_acc",
    "inst_level_loose_acc",
)
GATE = "prompt_level_strict_acc"
# HF Jobs $/hour (huggingface.co/docs/hub/jobs-pricing, Dec 2026); billed per minute.
HF_FLAVOR_PRICE = {
    "t4-small": 0.40,
    "l4x1": 0.80,
    "a10g-small": 1.00,
    "a10g-large": 1.50,
    "a100-large": 2.50,
}
JOB_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"


# ---------------------------------------------------------------- commands


def lm_eval_args(
    backend: str,
    model: str,
    out: Path | str,
    *,
    base_model: str | None = None,
    lora: bool = False,
    base_url: str | None = None,
    device: str | None = None,
    limit: int | None = None,
    concurrency: int = 4,
    max_gen_toks: int | None = None,
) -> list[str]:
    """The lm_eval command line for one model. `base_model` + `lora`: `model` is an adapter."""
    if backend == "openai":
        if not base_url:
            raise SystemExit("--backend openai needs a server URL for each model")
        url = base_url.rstrip("/") + "/chat/completions"
        margs = f"model={model},base_url={url},num_concurrent={concurrency},max_retries=3"
        cmd = ["lm_eval", "--model", "local-chat-completions", "--model_args", margs]
    elif backend == "hf":
        if lora:
            margs = f"pretrained={base_model},peft={model},dtype=bfloat16"
        else:
            margs = f"pretrained={model},dtype=bfloat16"
        cmd = ["lm_eval", "--model", "hf", "--model_args", margs, "--batch_size", "auto"]
        if device:
            cmd += ["--device", device]
    elif backend == "vllm":
        if lora:
            margs = (
                f"pretrained={base_model},lora_local_path={model},"
                "max_lora_rank=64,dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=4096"
            )
        else:
            margs = (
                f"pretrained={model},dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=4096"
            )
        cmd = ["lm_eval", "--model", "vllm", "--model_args", margs, "--batch_size", "auto"]
    else:
        raise SystemExit(f"unknown backend {backend!r}")
    cmd += [
        "--tasks",
        "ifeval",
        "--apply_chat_template",
        "--log_samples",
        "--output_path",
        str(out),
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    if max_gen_toks:
        cmd += ["--gen_kwargs", f"max_gen_toks={max_gen_toks}"]
    return cmd


def run(args: argparse.Namespace) -> int:
    out: Path = args.out
    jobs = [
        (
            "base",
            lm_eval_args(
                args.backend,
                args.base,
                out / "base",
                base_url=args.base_url,
                device=args.device,
                limit=args.limit,
                concurrency=args.concurrency,
                max_gen_toks=args.max_gen_toks,
            ),
        ),
        (
            "candidate",
            lm_eval_args(
                args.backend,
                args.candidate,
                out / "candidate",
                base_model=args.base,
                lora=args.lora,
                base_url=args.candidate_url or args.base_url,
                device=args.device,
                limit=args.limit,
                concurrency=args.concurrency,
                max_gen_toks=args.max_gen_toks,
            ),
        ),
    ]
    for name, cmd in jobs:
        if name == "base" and args.skip_base and find_samples(out / "base"):
            print("base: samples exist, skipping (--skip-base)")
            continue
        print("$", shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
    if args.dry_run:
        return 0
    return compare(out, args.tolerance)


def hf_job(args: argparse.Namespace) -> int:
    """Build (and with --launch, guard and submit) an HF Jobs run of both models with vLLM."""
    cand_path = args.candidate
    steps = ["set -euo pipefail", "pip install -q 'lm-eval[ifeval,vllm]' 'huggingface_hub[cli]'"]
    if args.lora:
        steps.append(f"hf download {shlex.quote(args.candidate)} --local-dir /tmp/adapter")
        cand_path = "/tmp/adapter"
    for name, model, lora in (("base", args.base, False), ("candidate", cand_path, args.lora)):
        cmd = lm_eval_args(
            "vllm", model, f"/tmp/ifeval/{name}", base_model=args.base, lora=lora, limit=args.limit
        )
        steps.append(shlex.join(cmd))
    steps.append(
        f"hf upload {shlex.quote(args.results_repo)} /tmp/ifeval {shlex.quote(args.tag)} "
        "--repo-type dataset --private"
    )
    script = " && ".join(steps)
    job = [
        "hf",
        "jobs",
        "run",
        "--flavor",
        args.flavor,
        "--timeout",
        args.timeout,
        "--secrets",
        "HF_TOKEN",
        JOB_IMAGE,
        "bash",
        "-c",
        script,
    ]
    hours = _hours(args.timeout)
    cost = HF_FLAVOR_PRICE.get(args.flavor, 2.5) * hours
    print(f"# worst case: {hours:g} h of {args.flavor} = ${cost:.2f} (HF bills per minute)")
    print(shlex.join(job))
    print(
        f"# then: hf download {args.results_repo} --repo-type dataset --include "
        f"'{args.tag}/*' --local-dir reports && "
        f"python -m guardrails.ifeval compare --out reports/{args.tag}"
    )
    if not args.launch:
        return 0
    import budget

    if not budget.guard("hf", cost, budget.load_env(), purpose="final-eval"):
        return 1
    subprocess.run(job, check=True)
    budget.record(
        "hf", cost, note=f"ifeval job {args.tag} (worst case, reconcile)", purpose="final-eval"
    )
    return 0


def _hours(timeout: str) -> float:
    units = {"s": 1 / 3600, "m": 1 / 60, "h": 1, "d": 24}
    if timeout[-1] in units:
        return float(timeout[:-1]) * units[timeout[-1]]
    return float(timeout) / 3600


# ---------------------------------------------------------------- compare


def find_samples(folder: Path) -> Path | None:
    files = sorted(folder.rglob("samples_ifeval_*.jsonl"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def load_samples(path: Path) -> dict[int, dict]:
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[int(row["doc_id"])] = {m: row[m] for m in METRICS if m in row}
    return rows


def _metric(rows: list[dict], m: str) -> float:
    """Prompt metrics are a bool per prompt; instruction metrics a list of bools per prompt."""
    if m.startswith("inst_level"):
        flat = [x for r in rows for x in r[m]]
        return sum(flat) / len(flat) if flat else float("nan")
    return sum(bool(r[m]) for r in rows) / len(rows) if rows else float("nan")


def paired(base: dict[int, dict], cand: dict[int, dict], n_boot: int = 2000, seed: int = 0) -> dict:
    ids = sorted(set(base) & set(cand))
    b, c = [base[i] for i in ids], [cand[i] for i in ids]
    rng = random.Random(seed)
    out: dict = {"prompts": len(ids), "metrics": {}}
    for m in METRICS:
        if not all(m in r for r in b + c):
            continue
        boots = []
        for _ in range(n_boot):
            idx = [rng.randrange(len(ids)) for _ in ids]
            boots.append(_metric([c[i] for i in idx], m) - _metric([b[i] for i in idx], m))
        boots.sort()
        out["metrics"][m] = {
            "base": _metric(b, m),
            "candidate": _metric(c, m),
            "delta": _metric(c, m) - _metric(b, m),
            "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
        }
    # McNemar exact test on prompt-level strict: prompts that flipped either way.
    lost = sum(bool(x[GATE]) and not bool(y[GATE]) for x, y in zip(b, c, strict=True))
    won = sum(not bool(x[GATE]) and bool(y[GATE]) for x, y in zip(b, c, strict=True))
    out["flips"] = {"lost": lost, "won": won, "mcnemar_p": mcnemar_exact(lost, won)}
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def render(result: dict, tolerance: float) -> str:
    lines = [
        "## IFEval regression check",
        "",
        f"{result['prompts']} prompts, paired by prompt. Gate: candidate {GATE} may drop at most "
        f"{tolerance:g} points. **{'PASS' if result['passed'] else 'FAIL'}**",
        "",
        "| metric | base | candidate | delta [95% CI] |",
        "|---|---:|---:|---:|",
    ]
    for m, s in result["metrics"].items():
        lo, hi = s["ci95"]
        lines.append(
            f"| {m} | {100 * s['base']:.1f} | {100 * s['candidate']:.1f} | "
            f"{100 * s['delta']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |"
        )
    f = result["flips"]
    lines += [
        "",
        f"Prompts flipped (strict): {f['lost']} lost, {f['won']} gained; "
        f"McNemar exact p = {f['mcnemar_p']:.3f}.",
    ]
    return "\n".join(lines) + "\n"


def compare(out: Path, tolerance: float = 2.0) -> int:
    paths = {name: find_samples(out / name) for name in ("base", "candidate")}
    missing = [k for k, v in paths.items() if v is None]
    if missing:
        raise SystemExit(f"no samples_ifeval_*.jsonl under {out}/{missing[0]}")
    result = paired(load_samples(paths["base"]), load_samples(paths["candidate"]))
    gate = result["metrics"][GATE]["delta"]
    result.update(
        {
            "tolerance": tolerance,
            "passed": gate >= -tolerance / 100,
            "samples": {k: str(v) for k, v in paths.items()},
        }
    )
    md = render(result, tolerance)
    print(md)
    (out / "ifeval.json").write_text(json.dumps(result, indent=1))
    (out / "ifeval.md").write_text(md)
    return 0 if result["passed"] else 1


# ---------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run lm-eval IFEval on base and candidate, then compare")
    p.add_argument("--backend", choices=("openai", "hf", "vllm"), default="openai")
    p.add_argument("--base", required=True, help="base model id (or served name)")
    p.add_argument("--candidate", required=True, help="trained model, adapter, or served name")
    p.add_argument("--lora", action="store_true", help="candidate is a LoRA adapter on --base")
    p.add_argument("--base-url", default=None, help="openai backend: base model server /v1")
    p.add_argument("--candidate-url", default=None, help="openai backend: candidate server /v1")
    p.add_argument("--device", default=None, help="hf backend: cuda, mps or cpu")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-gen-toks", type=int, default=None, help="override IFEval's 1280")
    p.add_argument("--limit", type=int, default=None, help="prompts, for a smoke run")
    p.add_argument("--skip-base", action="store_true", help="reuse existing base samples")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")

    j = sub.add_parser("hf-job", help="print or launch the same check on HF Jobs (vLLM)")
    j.add_argument("--base", required=True)
    j.add_argument("--candidate", required=True, help="Hub repo of the model or adapter")
    j.add_argument("--lora", action="store_true")
    j.add_argument("--results-repo", required=True, help="private HF dataset repo for outputs")
    j.add_argument("--tag", default="ifeval", help="folder in the results repo")
    j.add_argument("--flavor", default="a10g-small", choices=sorted(HF_FLAVOR_PRICE))
    j.add_argument("--timeout", default="1h", help="job cap; also the budget worst case")
    j.add_argument("--limit", type=int, default=None)
    j.add_argument("--launch", action="store_true", help="guard the HF budget and submit")

    for q in (p, sub.add_parser("compare", help="compare existing base/ and candidate/")):
        q.add_argument(
            "--out",
            type=Path,
            required=q is not p,
            default=None if q is not p else HERE / "reports" / "ifeval",
        )
        q.add_argument(
            "--tolerance",
            type=float,
            default=2.0,
            help="max drop in prompt-level strict accuracy, points",
        )
    args = parser.parse_args(argv)
    if args.cmd == "run":
        return run(args)
    if args.cmd == "hf-job":
        return hf_job(args)
    return compare(args.out, args.tolerance)


if __name__ == "__main__":
    sys.exit(main())
