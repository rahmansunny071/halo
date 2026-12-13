"""Launch memory-agent training on Hugging Face Jobs, under the HF budget guard.

HF has no console spending cap, so every launch goes through ``budget.py``: the estimate
(hours x the flavor's price x jobs) must fit under the 80% guard, each job gets a hard
``--timeout``, and the estimate is logged to the ledger when the jobs are submitted. Without
``--submit`` it only prints the ``hf jobs run`` commands, so nothing is uploaded or billed.

    python hfjobs/launch.py grpo --hours 1 --bucket hf://buckets/<user>/<bucket> \
        --dataset hf://datasets/<user>/<private-dataset> --model /outputs/<sft-run>/merged
    python hfjobs/launch.py sft --hours 3 --bucket ... --config <sft-config>.yaml \
        --data hf://buckets/<user>/<bucket>/data/sft
    python hfjobs/launch.py grpo ... --submit     # guard, submit, log the estimate

``grpo-smoke`` is kept as an alias of ``grpo``; ``--config`` and ``--max-steps`` pick the run.
``--model`` (an HF repo id, or a path under ``/outputs``, i.e. in ``--bucket``) is what vLLM serves
and what the trainer starts from, as ``modal/train.py grpo`` does; it defaults to the base model.
vLLM's window is capped at ``GRPO_MAX_LEN`` as on Modal.

Code reaches the job as a read-only volume of ``memory-agent/`` (the hf CLI syncs a local
directory to a private bucket in your namespace first), so this needs the team lead's OK the
first time: it is an upload, though a private one. Pass ``--code-dir`` a clean copy
(``git archive HEAD memory-agent | tar -x -C <dir>``) so the sync skips ``.venv``, ``demo-app``
and anything git ignores.

Reward keys reach the trainer only, read from your environment (never typed on the command
line): ``--judge-key`` for the reward judge, ``--whitecircle`` for the White Circle term.

GRPO runs as two jobs in one network group, as in Halo's ``human-docs/huggingface-jobs.md``:
the vLLM rollout server and the trainer, each on one GPU.
After every submit (GRPO or SFT), ``hfjobs/watch.sh`` starts detached (log in
``~/.halo-budget/watch/``): it outlives this process, cancels one job when the other ends, and
raises a desktop alert on any failure, so a failure shows up here before the provider's email.

``--resume /outputs/<run>/checkpoint-N`` continues a GRPO run from a checkpoint in the outputs
bucket, wherever it was trained (Modal copies its checkpoints there too); ``--max-steps`` caps the
resumed run. Exact resume needs the same topology (world size, parallel sizes, optimizer), which
both providers' one-trainer-GPU layout keeps.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR))

import budget  # noqa: E402

TRAIN_IMAGE = {
    "rtx-pro-6000": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "h200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
}
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PRICE_PER_HOUR = {"rtx-pro-6000": 2.75, "h200": 5.00}  # `hf jobs hardware`, Dec 3 2026
# Eval-only flavors (one vLLM + eval.py in one job). L40S: HF Jobs pricing page, Dec 6 2026.
EVAL_PRICE_PER_HOUR = {"l40sx1": 1.80, "a100-large": 2.50, **PRICE_PER_HOUR}
EVAL_MAX_LEN = 32768  # as on Modal (modal/train.py EVAL_MAX_LEN)
EVAL_WAIT_S = 1200  # vLLM start wait; 2 minutes was too short on HF (Dec 4)
DATA_RO = "/mnt/ext"
EVAL_FLUSH_S = 120  # wait before exit so the bucket mount uploads the last files
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
CODE_MOUNT = "/opt/memory-agent"
DATA_MOUNT = "/mnt/halo/data/rl"  # the dataset repo holds train.jsonl; same path as on Modal
OUT_MOUNT = "/outputs"
SFT_DATA_MOUNT = "/mnt/halo/data/sft"  # where the SFT configs read their JSONL, as on Modal
# The served window bounds a rollout's whole trajectory; unbounded (262k), one episode ran to ~150k
# tokens and the trainer ran out of the H200's memory. Same as Modal's.
GRPO_MAX_LEN = 32768
LOOKUP_PIP = "model2vec>=0.6,<0.13"  # pyproject.toml's `lookup` extra


def vllm_command(
    flavor: str, timeout: str, group: str, model: str = MODEL, bucket: str | None = None
) -> list[str]:
    """The rollout server, with the flags Halo's RL compose file passes (weight sync over NCCL).

    A `model` under OUT_MOUNT is read from `bucket`, mounted read-only.
    """
    serve = [
        "vllm",
        "serve",
        model,
        "--max-model-len",
        str(GRPO_MAX_LEN),
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--gpu-memory-utilization",
        "0.85",
        "--weight-transfer-config",
        '{"backend": "nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
    ]
    return [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--name",
        f"{group}-vllm",
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--network-group",
        group,
        "--network-alias",
        "vllm",
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "--secrets",
        "HF_TOKEN",
        *(["-v", f"{bucket}:{OUT_MOUNT}:ro"] if _in_bucket(model) else []),
        VLLM_IMAGE,
        "--",
        *serve,
    ]


def trainer_command(
    flavor: str,
    timeout: str,
    group: str,
    script: str,
    config: str,
    dataset: str,
    bucket: str,
    judge_key: str | None = None,
    whitecircle: bool = False,
    code_dir: Path = AGENT_DIR,
    resume: str | None = None,
    max_steps: int | None = None,
    model: str = MODEL,
) -> list[str]:
    inner = (
        # lookup v2's embedder (the `lookup` extra) is not in the Halo image
        f"(python -c 'import model2vec' 2>/dev/null || "
        f"pip install -q {shlex.quote(LOOKUP_PIP)}) && "
        f"cd /workspace && PYTHONPATH=/workspace:{CODE_MOUNT} torchrun --nproc_per_node=1 "
        f"{CODE_MOUNT}/{script} {CODE_MOUNT}/{config} "
        f"--output_dir={OUT_MOUNT}/{group} "  # the config reads its dataset from DATA_MOUNT
        f"--model_name_or_path={shlex.quote(model)} "  # the model vLLM serves (an SFT merge)
        f'"--rollout_server_url=http://${{HF_NETWORK_GROUP_PREFIX}}vllm:8000"'
        # FlashAttention does not run on the RTX PRO 6000 (Halo's human-docs/huggingface-jobs.md)
        + (" --attn_implementation=sdpa" if flavor.startswith("rtx") else "")
        # a checkpoint under the outputs bucket, e.g. /outputs/<run>/checkpoint-5 (written on any
        # provider: the bucket is the checkpoints' home)
        + (f" --resume_from_checkpoint={shlex.quote(resume)}" if resume else "")
        + (f" --max_steps={max_steps}" if max_steps else "")
    )
    return [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--name",
        f"{group}-trainer",
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--network-group",
        group,
        "--secrets",
        "HF_TOKEN",
        # the reward judge's key (the config's environment_kwargs.judge), when one is set
        *(["--secrets", judge_key] if judge_key else []),
        *(["--secrets", "WHITECIRCLE_API_KEY"] if whitecircle else []),
        "-e",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e",
        "HALO_IN_CONTAINER=1",
        # one judge spend total for every environment actor, so max_spend caps the run
        "-e",
        "MEMORY_AGENT_JUDGE_TALLY=/tmp/judge-spend.json",
        "-v",
        f"{code_dir}:{CODE_MOUNT}:ro",
        "-v",
        f"{dataset}:{DATA_MOUNT}",
        "-v",
        f"{bucket}:{OUT_MOUNT}",
        TRAIN_IMAGE[flavor],
        "--",
        "bash",
        "-lc",
        inner,
    ]


def sft_command(
    flavor: str,
    timeout: str,
    name: str,
    config: str,
    bucket: str,
    data: str,
    code_dir: Path = AGENT_DIR,
    resume: str | None = None,
) -> list[str]:
    """SFT in one job; `data` (an hf://buckets/... or hf://datasets/... path holding the JSONL) is
    mounted read-only at SFT_DATA_MOUNT, where the configs' `dataset:` entries point."""
    inner = (
        f"cd /workspace && halo launch sft {CODE_MOUNT}/{config} -- "
        f"--output_dir={OUT_MOUNT}/{name} --report_to=none"
        + (" --attn_implementation=sdpa" if flavor.startswith("rtx") else "")
        + (f" --resume_from_checkpoint={shlex.quote(resume)}" if resume else "")
    )
    return [
        "hf",
        "jobs",
        "run",
        "--detach",
        "--name",
        name,
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--secrets",
        "HF_TOKEN",
        "-e",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e",
        f"HF_HOME={OUT_MOUNT}/hf",
        "-v",
        f"{code_dir}:{CODE_MOUNT}:ro",
        "-v",
        f"{data}:{SFT_DATA_MOUNT}:ro",
        "-v",
        f"{bucket}:{OUT_MOUNT}",
        TRAIN_IMAGE[flavor],
        "--",
        "bash",
        "-lc",
        inner,
    ]


def _in_bucket(model: str) -> bool:
    return model == OUT_MOUNT or model.startswith(f"{OUT_MOUNT}/")


def eval_command(
    flavor: str,
    timeout: str,
    name: str,
    model: str,
    files: list[str],
    data: str,
    bucket: str,
    code_dir: Path = AGENT_DIR,
    workers: int = 32,
    seed: int = 0,
    lora: str | None = None,
    max_lora_rank: int = 64,
) -> list[str]:
    """External-benchmark eval: vLLM and eval.py in ONE job, no judge key.

    With `lora`, vLLM serves the base `model` and the adapter as `memory-agent` (the base keeps its
    own name), so eval.py calls the adapter. Paths under /outputs are read from `--bucket`, which is
    mounted there: e.g. `--model /outputs/sft-v2/merged --lora /outputs/grpo-ab-b/checkpoint-300`.

    Judge-only probes are judged afterwards from the saved replies (`rejudge.py`), as on Modal.
    Every file gets its own `--out` folder with `--resume`, so a timeout keeps finished episodes.
    """
    out = f"{OUT_MOUNT}/ext-evals/{name}"
    naming = (
        ["--enable-lora", "--max-lora-rank", str(max_lora_rank),
         "--lora-modules", f"memory-agent={lora}"]
        if lora else ["--served-model-name", "memory-agent"]
    )
    serve = shlex.join([
        "vllm", "serve", model, *naming, "--host", "127.0.0.1",
        "--port", "8000", "--dtype", "auto", "--gpu-memory-utilization", "0.90",
        "--max-model-len", str(EVAL_MAX_LEN), "--enable-prefix-caching",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
    ])
    wait = (
        "python3 - <<'PY'\n"
        "import time, urllib.request\n"
        f"end = time.time() + {EVAL_WAIT_S}\n"
        "while True:\n"
        "    try:\n"
        "        urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=5); break\n"
        "    except Exception:\n"
        "        if time.time() > end: raise SystemExit('vLLM did not start')\n"
        "        time.sleep(5)\n"
        "PY"
    )
    runs = " && ".join(
        f"python3 -u eval.py --model memory-agent --base-url http://127.0.0.1:8000/v1 "
        f"--data {DATA_RO}/{shlex.quote(f)} --seed {seed} --workers {workers} "
        f"--out {out}/{shlex.quote(Path(f).stem)} --resume"
        for f in files
    )
    inner = (
        f"set -e; mkdir -p {out}; export PYTHONDONTWRITEBYTECODE=1; "
        f"(python3 -c 'import pydantic, openai' || pip install -q 'pydantic>=2.6,<3' "
        f"'openai>=1.44,<3'); "
        f"{serve} > {out}/vllm.log 2>&1 & "
        f"{wait}\n"
        f"cd {CODE_MOUNT} && {runs}; "
        # The bucket mount uploads files after they close; a container that exits right away
        # drops the last ones. Copy vLLM's log, flush, and wait.
        f"date -u > {out}/DONE; sync; sleep {EVAL_FLUSH_S}; ls -la {out}/*/"
    )
    return [
        "hf", "jobs", "run", "--detach", "--name", name, "--flavor", flavor,
        "--timeout", timeout, "--secrets", "HF_TOKEN",
        "-e", f"HF_HOME={OUT_MOUNT}/hf",
        "-v", f"{code_dir}:{CODE_MOUNT}:ro",
        "-v", f"{data}:{DATA_RO}:ro",
        "-v", f"{bucket}:{OUT_MOUNT}",
        VLLM_IMAGE, "--", "bash", "-lc", inner,
    ]  # fmt: skip


def suite_command(
    flavor: str,
    timeout: str,
    name: str,
    model: str,
    data: str,
    bucket: str,
    code_dir: Path = AGENT_DIR,
    workers: int = 32,
    seed: int = 0,
    judge_key: str | None = None,
) -> list[str]:
    """`run_eval.sh --suite external` in one job: the judges' harness (lookup v2, prompt v2) on the
    outside sets mounted from `data`, results in the bucket. The judge runs in the job when
    `judge_key` is passed as a secret; vLLM gets 15 minutes to come up (start watchdog)."""
    out = f"{OUT_MOUNT}/ext-evals/{name}"
    work = f"/tmp/ext-evals/{name}"  # the bucket mount fails small appends (EIO); copy out instead
    run = shlex.join([
        "bash", f"{CODE_MOUNT}/run_eval.sh", "--model", model, "--seed", str(seed),
        "--suite", "external", "--data-dir", DATA_RO, "--vllm", "local", "--workers", str(workers),
        "--judge", "on" if judge_key else "off", "--out", work,
    ])
    inner = (
        f"set -o pipefail; mkdir -p {out} {work}; "
        "export PYTHONDONTWRITEBYTECODE=1 VLLM_STARTUP_SECONDS=900; "
        f"(while sleep 300; do cp -r {work}/. {out}/; done) & "
        f"{run} 2>&1 | tee {work}/run.log; rc=$?; "
        f"echo $rc > {work}/EXIT; date -u > {work}/DONE; kill %1; cp -r {work}/. {out}/; sync; "
        f"sleep {EVAL_FLUSH_S}; exit $rc"
    )
    return [
        "hf", "jobs", "run", "--detach", "--name", name, "--flavor", flavor,
        "--timeout", timeout, "--secrets", "HF_TOKEN",
        *(["--secrets", judge_key] if judge_key else []),
        "-e", f"HF_HOME={OUT_MOUNT}/hf",
        "-v", f"{code_dir}:{CODE_MOUNT}:ro",
        "-v", f"{data}:{DATA_RO}:ro",
        "-v", f"{bucket}:{OUT_MOUNT}",
        VLLM_IMAGE, "--", "bash", "-lc", inner,
    ]  # fmt: skip


def estimate(flavor: str, hours: float, jobs: int) -> float:
    return round(EVAL_PRICE_PER_HOUR[flavor] * hours * jobs, 2)


def timeout_for(hours: float) -> str:
    return f"{max(1, round(hours * 60))}m"


def plan(args: argparse.Namespace) -> tuple[list[list[str]], float, str]:
    timeout = timeout_for(args.hours)
    if args.cmd in GRPO_NAMES:
        group = f"memgrpo-{uuid.uuid4().hex[:6]}"
        cmds = [
            vllm_command(args.flavor, timeout, group, args.model, args.bucket),
            trainer_command(
                args.flavor,
                timeout,
                group,
                "grpo/train_memory_grpo.py",
                args.config,
                args.dataset,
                args.bucket,
                args.judge_key,
                args.whitecircle,
                Path(args.code_dir),
                args.resume,
                args.max_steps,
                args.model,
            ),
        ]
        return cmds, estimate(args.flavor, args.hours, 2), group
    if args.cmd == "eval" and args.suite == "external":
        name = f"memsuite-{args.label}-{uuid.uuid4().hex[:4]}"
        cmd = suite_command(
            args.flavor, timeout, name, args.model, args.data, args.bucket, Path(args.code_dir),
            args.workers, judge_key=args.judge_key,
        )
        return [cmd], estimate(args.flavor, args.hours, 1), name
    if args.cmd == "eval":
        name = f"memext-{args.label}-{uuid.uuid4().hex[:4]}"
        cmd = eval_command(
            args.flavor, timeout, name, args.model, args.files, args.data, args.bucket,
            Path(args.code_dir), args.workers, lora=args.lora, max_lora_rank=args.max_lora_rank,
        )
        return [cmd], estimate(args.flavor, args.hours, 1), name
    name = f"memsft-{uuid.uuid4().hex[:6]}"
    cmd = sft_command(
        args.flavor, timeout, name, args.config, args.bucket, args.data, Path(args.code_dir),
        args.resume,
    )
    return [cmd], estimate(args.flavor, args.hours, 1), name


GRPO_NAMES = ("grpo", "grpo-smoke")  # grpo-smoke: the old name, kept as an alias


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("grpo", "sft", "eval"):
        p = sub.add_parser(name, aliases=["grpo-smoke"] if name == "grpo" else [])
        flavors = EVAL_PRICE_PER_HOUR if name == "eval" else PRICE_PER_HOUR
        p.add_argument("--flavor", choices=sorted(flavors),
                       default="l40sx1" if name == "eval" else "rtx-pro-6000")
        p.add_argument("--hours", type=float, required=True, help="hard timeout per job")
        p.add_argument("--bucket", required=True, help="hf://buckets/<user>/<bucket> for outputs")
        p.add_argument("--submit", action="store_true", help="guard, submit and log; else print")
        p.add_argument(
            "--code-dir", default=str(AGENT_DIR), help="clean copy of memory-agent/ to mount"
        )
        if name == "grpo":
            p.add_argument("--config", default="grpo/grpo-smoke.yaml")
            p.add_argument(
                "--model",
                default=MODEL,
                help=f"HF repo id or a path under {OUT_MOUNT} (in --bucket): served by vLLM and "
                "the trainer's starting point",
            )
            p.add_argument("--dataset", required=True, help="hf://datasets/<user>/<name> mount")
            p.add_argument(
                "--judge-key",
                choices=["OPENROUTER_API_KEY", "OPENAI_API_KEY"],
                default=None,
                help="pass this key to the trainer as a secret, for environment_kwargs.judge",
            )
            p.add_argument(
                "--whitecircle",
                action="store_true",
                help="pass WHITECIRCLE_API_KEY to the trainer, for the White Circle reward term",
            )
            p.add_argument("--max-steps", type=int, default=None, help="override max_steps")
        elif name == "eval":
            p.add_argument("--model", required=True, help="HF repo id or a path in the bucket")
            p.add_argument("--label", required=True, help="short run label, e.g. rl300")
            p.add_argument("--data", required=True, help="hf://buckets/... holding the JSONL files")
            p.add_argument("--files", nargs="+", default=[], help="episode files in --data")
            p.add_argument("--suite", choices=["files", "external"], default="files",
                           help="external: run_eval.sh --suite external on --data (no --files)")
            p.add_argument("--judge-key", choices=["OPENROUTER_API_KEY"], default=None,
                           help="--suite external: judge in the job with this secret")
            p.add_argument("--workers", type=int, default=32)
            p.add_argument("--lora", default=None,
                           help="adapter dir; served as memory-agent on top of --model")
            p.add_argument("--max-lora-rank", type=int, default=64,
                           help="the adapter's r (adapter_config.json)")
        else:
            p.add_argument("--config", required=True, help="SFT config, relative to memory-agent/")
            p.add_argument(
                "--data",
                required=True,
                help=f"hf://buckets/... or hf://datasets/... holding the JSONL, mounted read-only "
                f"at {SFT_DATA_MOUNT}",
            )
        p.add_argument(
            "--resume",
            default=None,
            help=f"checkpoint to resume, e.g. {OUT_MOUNT}/<run>/checkpoint-5",
        )
    args = ap.parse_args(argv)
    if args.cmd == "eval" and (args.suite == "files") != bool(args.files):
        ap.error("eval needs --files, or --suite external without --files")
    cmds, cost, label = plan(args)
    for cmd in cmds:
        print(shlex.join(cmd))
    print(f"estimate: ${cost:.2f} on hf ({len(cmds)} job(s), hard timeout {args.hours} h each)")
    if not args.submit:
        print("dry run: nothing submitted (add --submit)")
        return 0
    purpose = "final-eval" if args.cmd == "eval" else "training"
    if not budget.guard("hf", cost, budget.load_env(), purpose=purpose):
        return 1
    ids = []
    for cmd in cmds:
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
        print(out, end="")
        ids.append(job_id(out))
    budget.record("hf", cost, f"{args.cmd} {label} (estimate; timeout-capped)", purpose)
    print(f"submitted {label}; logged ${cost:.2f} to the hf ledger. Check with `hf jobs ps`.")
    if all(ids):  # GRPO: trainer, then its vLLM partner; SFT or eval: the one job
        log = start_watcher(ids[-1], ids[0] if len(ids) > 1 else None, label)
        print(f"watcher running (survives this shell): tail -f {log}")
    return 0


def job_id(output: str) -> str | None:
    """`owner/id` from the `url=.../jobs/<owner>/<id>` line `hf jobs run --detach` prints."""
    match = re.search(r"huggingface\.co/jobs/([^/\s]+/[0-9a-f]+)", output)
    return match.group(1) if match else None


def start_watcher(trainer: str, vllm: str | None, label: str) -> Path:
    """Start hfjobs/watch.sh detached: it keeps watching and alerting after this process exits."""
    owner = trainer.split("/")[0]
    jobs = [trainer] if vllm is None else [trainer, vllm]
    log = Path.home() / ".halo-budget" / "watch" / f"{label}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        subprocess.Popen(
            [
                str(AGENT_DIR / "hfjobs" / "watch.sh"),
                owner,
                *(j.split("/")[1] for j in jobs),
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return log


if __name__ == "__main__":
    sys.exit(main())
