"""Memory-agent training on Modal: SFT, adapter merge, and environmental GRPO.

Everything reads and writes the ``halo-runs`` volume, mounted at ``/mnt/halo``:

    /mnt/halo/data/sft/train.jsonl     teacher.py rows (messages + tools)
    /mnt/halo/data/rl/train.jsonl      halo_env.dataset_row() rows (prompt + episode JSON)
    /mnt/halo/outputs/<run>/           checkpoints, logs; SFT adds <run>/merged/ after `merge`
    /mnt/halo/hf/                      Hugging Face cache (base weights)

Data reaches the volume only with the team lead's OK (`modal volume put halo-runs ...`); it is
never committed. Every paid entrypoint runs the budget guard first (purpose ``training``) and
every GPU function has a hard timeout of ``--hours``.

GRPO needs a vLLM rollout server beside the trainer. Two Modal containers can't reach each other,
so GRPO runs in one container with two GPUs: vLLM on GPU 1
from its own virtualenv (``/opt/vllm``; Halo's training image has no vLLM), the trainer on GPU 0,
talking over localhost. The same vLLM version as Halo's vLLM image, so the weight sync matches the
pairing proven on HF Jobs.

Checkpoints land on the volume (``outputs/<run>/checkpoint-<step>``, adapter plus optimizer state)
and SFT, GRPO and eval outputs are copied to the private HF bucket every ``SYNC_EVERY`` seconds and
when the job ends however it ends, so a run can resume on Modal, HF Jobs or another provider
(``--resume <checkpoint dir>``). Launch paid runs with ``modal/launch.sh``: it detaches the run
from the agent's session, so a session restart neither kills the run nor its log.

Launches fail fast: the container marks itself up in a ``modal.Dict``; if it is not up within
``START_TIMEOUT`` (a container crash-looping at startup never is, and Modal keeps restarting it),
the launcher cancels the run and raises a desktop ALERT. ``tests/test_modal_train.py`` checks every
function declares the same secrets and volumes on the Mac and in the container.

Run from ``memory-agent/``:

    modal run modal/train.py::dry_run                                   # CPU, no data, cents
    modal run modal/train.py::sft --run sft-v12 --hours 3
    modal run modal/train.py::sft --run sft-v12 --hours 3 \\
        --resume /mnt/halo/outputs/sft-v12/checkpoint-25
    modal run modal/train.py::merge --run sft-v12
    modal run modal/train.py::merge --run grpo-main --step 50          # checkpoint-50 -> merged-50
    modal run modal/train.py::grpo --run grpo-smoke --config grpo/grpo-smoke.yaml --hours 1
    modal run modal/train.py::grpo --run grpo-main --config grpo/grpo-main.yaml --hours 8 \\
        --model /mnt/halo/outputs/sft-v12/merged
    modal run modal/train.py::grpo --run grpo-main --config grpo/grpo-main.yaml --hours 8 \\
        --model ... --resume /mnt/halo/outputs/grpo-main/checkpoint-50
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from pathlib import Path

import modal

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_VERSION = "0.32.0"  # the version in Halo's vllm image (halo:vllm-0.32.0-1.3.0)
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
AGENT_DIR = Path(__file__).resolve().parents[1]
REMOTE_DIR = "/opt/memory-agent"
ROOT = "/mnt/halo"
PORT = 8000
# Fail fast: a container that crash-loops at startup never runs its body, and Modal keeps restarting
# it (`retries`, set to 0 on every GPU function, covers only failures inside the body), so the
# per-function timeouts never start counting.
# Each container marks itself up in the run's Dict; if it is not up within this window, the
# launcher cancels the run and alerts.
START_TIMEOUT = 15 * 60  # cold start: image pull and container boot
VLLM_TIMEOUT = 25 * 60  # vLLM loads the weights and compiles before /health answers
GPU = "H100"
GPU_PRICE = 4.29  # $/h for an H100, `modal billing rates`, Dec 4 2026
GRPO_GPU = "H200:2"  # vLLM and the trainer, one GPU each, in one container
GRPO_PRICE = 2 * 4.99  # $/h for two H200s, `modal billing rates`, Dec 4 2026
CKPT_BUCKET = "hf://buckets/Sajjadur/halo-runs"  # private; every provider's runs copy here
SYNC_EVERY = 10 * 60  # seconds between checkpoint copies to the bucket
# Ray (the trainer's environment workers) keeps unix sockets in TMPDIR, and they don't work on the
# network volume: with TMPDIR on /mnt/halo, ray.init times out (probed Dec 4). Keep it local.
# The reward judge's spend total, shared by every environment actor so `max_spend` caps the run.
GRPO_LOCAL_ENV = {"TMPDIR": "/tmp", "MEMORY_AGENT_JUDGE_TALLY": "/tmp/judge-spend.json"}

app = modal.App("halo-memory-train")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
# GRPO's reward keys (the judge, White Circle). Unconditional: a dependency list that differs
# between the local run and the container (e.g. keyed on sys.argv) fails container startup.
REWARD_SECRETS = [
    modal.Secret.from_name("openrouter-secret"),
    modal.Secret.from_name("whitecircle-secret"),
]

CACHE_ENV = {
    "HF_HOME": f"{ROOT}/hf",
    "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
    "TMPDIR": f"{ROOT}/tmp",
    "HALO_DATA_ROOT": ROOT,
}
CODE_IGNORE = [
    "**/.venv/**",
    "**/__pycache__/**",
    "**/.pytest_cache/**",
    "demo-app/**",
]

TRAIN_ENV = {
    "PYTHONPATH": f"/workspace:{REMOTE_DIR}",
    "HALO_IN_CONTAINER": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    **CACHE_ENV,
}
_halo = modal.Image.from_registry(TRAIN_IMAGE).entrypoint([])
train_image = _halo.env(TRAIN_ENV).add_local_dir(AGENT_DIR, REMOTE_DIR, ignore=CODE_IGNORE)
# vLLM in its own virtualenv (its torch differs from the trainer's), patched the way Halo's own
# vLLM image is (Dockerfile.vllm): the trainer refuses a server that doesn't report Halo's patches,
# because unpatched weight updates land wrong behind a 200. The image build runs Halo's own checks
# (source patches, NCCL pin, parity, verify_image), so a mismatch fails the build, not a GPU run.
# Built before TRAIN_ENV is set: TMPDIR points at the volume, which isn't mounted during the build.
HALO_DIR = AGENT_DIR.parent
VLLM_PY = "/opt/vllm/bin/python"
VLLM_SITE = "/opt/vllm/lib/python3.12/site-packages"
VLLM_ENV = {  # the vLLM process only; never the trainer's
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_NCCL_SO_PATH": f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2",
}
_vllm_env = " ".join(f"{k}={v}" for k, v in VLLM_ENV.items())
_patches = [
    "vllm_layerwise_reload_patch.py",
    "vllm_weight_transfer_reinit_patch.py",
    "vllm_reasoning_forced_end_patch.py",
    "vllm_thinking_budget_completion_patch.py",
    "vllm_image_identity_patch.py",
    "vllm_topp_split_guard_patch.py",
    "sitecustomize.py",
]
grpo_image = (
    _halo.run_commands(
        "uv --version || pip install uv",
        "uv venv /opt/vllm --python 3.12",
        f"uv pip install --python {VLLM_PY} vllm=={VLLM_VERSION}",
    )
    .add_local_dir(HALO_DIR / "docker", "/opt/halo-docker", copy=True)
    .add_local_file(HALO_DIR / "uv.lock", "/opt/halo-docker/uv.lock", copy=True)
    .run_commands(
        "mkdir -p /opt/halo /opt/vllm_patches",
        "cp /opt/halo-docker/engine_source_patch.py "
        "/opt/halo-docker/vllm/patches/patch_vllm_source.py /opt/halo/",
        f"cd /opt/halo && {VLLM_PY} patch_vllm_source.py",
        "cd /opt/halo-docker/vllm/patches && cp " + " ".join(_patches) + " /opt/vllm_patches/",
        "cp /opt/halo-docker/vllm/plugins/gpt_oss_text_tool_parser.py "
        "/opt/halo-docker/vllm/plugins/gpt_oss_reasoning_parser.py /opt/",
        f"NCCL_V=$({VLLM_PY} /opt/halo-docker/nccl_pin.py /opt/halo-docker/uv.lock)"
        f' && uv pip install --python {VLLM_PY} --no-deps "nvidia-nccl-cu13==$NCCL_V"'
        f" && {VLLM_PY} /opt/halo-docker/nccl_pin.py /opt/halo-docker/uv.lock --verify",
        f"test -f {VLLM_ENV['VLLM_NCCL_SO_PATH']}",
        "mkdir -p /opt/nccl_compat/halo/weight_sync/transport"
        " && touch /opt/nccl_compat/halo/__init__.py /opt/nccl_compat/halo/weight_sync/__init__.py"
        " /opt/nccl_compat/halo/weight_sync/transport/__init__.py"
        " && echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *'"
        " > /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py",
        f"cd /tmp && {_vllm_env} {VLLM_PY} /opt/halo-docker/vllm/parity/check.py "
        "/opt/halo-docker/vllm/parity",
        f"cd /tmp && {_vllm_env} {VLLM_PY} /opt/halo-docker/vllm/verify_image.py release "
        f"{VLLM_VERSION}",
    )
    .env(TRAIN_ENV)
    .add_local_dir(AGENT_DIR, REMOTE_DIR, ignore=CODE_IGNORE)
)


def _sh(cmd: str) -> None:
    import subprocess

    print(f"$ {cmd}", flush=True)
    subprocess.run(["bash", "-lc", cmd], cwd="/workspace", check=True)


def restart_point(out: Path) -> str | None:
    """Where a (re)started GRPO job resumes: the last full checkpoint in `out` (trainer state
    saved), or None. A non-empty `out` with no checkpoint (a preempted attempt that never reached
    one) is renamed aside, since the trainer refuses a non-empty output_dir."""
    if not out.exists() or not any(out.iterdir()):
        return None
    steps = [
        (int(d.name.split("-")[1]), d)
        for d in out.glob("checkpoint-*")
        if d.name.split("-")[1].isdigit() and (d / "trainer_state.json").exists()
    ]
    if steps:
        last = max(steps)[1]
        print(f"resuming from {last}", flush=True)
        return str(last)
    aside = out.with_name(f"{out.name}.attempt-{int(time.time())}")
    out.rename(aside)
    print(f"no checkpoint in {out}; moved the earlier attempt to {aside}", flush=True)
    return None


def _run_until_stop(cmd: str, stop: Path, every: float = 15, cwd: str = "/workspace") -> None:
    """`_sh`, but the trainer is stopped (and the job fails) once `stop` exists: the RL judge
    writes it when it can't grade any more (spend cap, endpoint down), so no step trains on
    episodes with skipped judgments."""
    import subprocess

    print(f"$ {cmd}", flush=True)
    proc = subprocess.Popen(["bash", "-lc", cmd], cwd=cwd)
    while proc.poll() is None:
        if stop.exists():
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise RuntimeError(f"stopped by the RL judge: {stop.read_text()}")
        time.sleep(every)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def wait_for(
    state,
    keys: tuple[str, ...],
    timeout: float,
    alive=lambda: True,
    sleep=time.sleep,
    clock=time.time,
) -> bool:
    """True once every key is in `state`; False after `timeout` seconds or once `alive()` fails."""
    start = clock()
    while not all(k in state for k in keys):
        if clock() - start > timeout or not alive():
            return False
        sleep(5)
    return True


def alert(message: str) -> None:
    """Print an ALERT line and, on a Mac, raise a desktop notification (best effort)."""
    import subprocess

    print(f"ALERT: {message}", file=sys.stderr, flush=True)
    if sys.platform == "darwin":
        text = message.replace('"', "'")
        subprocess.run(
            ["osascript", "-e", f'display notification "{text}" with title "Halo training"'],
            check=False,
        )


def _mkdirs() -> None:
    for sub in ("hf/datasets", "tmp", "outputs", "data/sft", "data/rl"):
        Path(ROOT, sub).mkdir(parents=True, exist_ok=True)


# --- SFT and merge -------------------------------------------------------------------------------


@app.function(image=train_image, gpu=GPU, retries=0, volumes={ROOT: volume}, secrets=[hf_secret])
def sft_job(run: str, config: str, resume: str | None = None) -> None:
    modal.Dict.from_name(f"halo-sft-{run}", create_if_missing=True)["up"] = True
    _mkdirs()
    with _synced(f"outputs/{run}", run):
        _sh(sft_command(run, config, resume))


def sft_command(run: str, config: str, resume: str | None) -> str:
    return (
        f"halo launch sft {REMOTE_DIR}/{config} -- "
        f"--output_dir={ROOT}/outputs/{run} --report_to=none"
        + (f" --resume_from_checkpoint={resume}" if resume else "")
    )


@app.function(
    image=train_image,
    gpu=GPU,
    retries=0,
    volumes={ROOT: volume},
    secrets=[hf_secret],
    timeout=40 * 60,
)
def merge_job(run: str, step: int = 0) -> None:
    out = f"{ROOT}/outputs/{run}"
    adapter, target = merge_paths(Path(out), step)
    print(f"merging {adapter} into {target}", flush=True)
    _sh(
        "python scripts/after_training/merge_peft_adapters.py "
        f"--adapter_dir {adapter} --output_dir {target}"
    )
    _sync_to_bucket(f"outputs/{run}", run)


def merge_paths(out: Path, step: int = 0) -> tuple[Path, Path]:
    """(adapter, merged dir): the final adapter into ``merged``, or ``checkpoint-<step>`` into
    ``merged-<step>`` so earlier GRPO checkpoints can be evaluated beside the last one."""
    if not step:
        return adapter_dir(out), out / "merged"
    adapter = out / f"checkpoint-{step}"
    if not (adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"no adapter in {adapter}")
    return adapter, out / f"merged-{step}"


def adapter_dir(out: Path) -> Path:
    """The run's final adapter: ``out`` itself if it holds one, else its last ``checkpoint-N``.

    Halo's trainer saves adapters only into checkpoint directories (Dec 5 SFT smoke), so the run's
    top directory has no ``adapter_config.json``.
    """
    if (out / "adapter_config.json").exists():
        return out
    steps = [
        (int(d.name.split("-")[1]), d)
        for d in out.glob("checkpoint-*")
        if d.name.split("-")[1].isdigit() and (d / "adapter_config.json").exists()
    ]
    if not steps:
        raise FileNotFoundError(f"no adapter in {out} or its checkpoints")
    return max(steps)[1]


# --- GRPO: vLLM and the trainer in one container, two GPUs ---------------------------------------


def vllm_command(model: str) -> list[str]:
    """The rollout server, with the flags Halo's RL compose file passes (weight sync over NCCL)."""
    return [
        "/opt/vllm/bin/vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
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


def trainer_command(
    run: str, config: str, model: str | None, resume: str | None, max_steps: int = 0
) -> str:
    overrides = f"--output_dir={ROOT}/outputs/{run} --rollout_server_url=http://127.0.0.1:{PORT}"
    if model:
        overrides += f" --model_name_or_path={model}"
    if resume:
        overrides += f" --resume_from_checkpoint={resume}"
    if max_steps:  # stop early (the constant LR schedule doesn't depend on it), resume later
        overrides += f" --max_steps={max_steps}"
    return (
        "torchrun --nproc_per_node=1 "
        f"{REMOTE_DIR}/grpo/train_memory_grpo.py {REMOTE_DIR}/{config} {overrides}"
    )


def _sync_to_bucket(local: str, remote: str) -> None:
    """Commit the volume and copy ROOT/<local> to the private HF bucket at <remote> (best effort;
    the volume keeps the original)."""
    import subprocess

    volume.commit()
    if Path(ROOT, local).exists():
        subprocess.run(
            ["hf", "buckets", "sync", f"{ROOT}/{local}", f"{CKPT_BUCKET}/{remote}"], check=False
        )


@contextlib.contextmanager
def _synced(local: str, remote: str, every: float = SYNC_EVERY, sync=None):
    """Copy ROOT/<local> to the bucket every `every` seconds while the body runs, and once more
    when it ends, however it ends (crash, Modal's timeout, a cancel): a lost container then costs
    at most `every` seconds of saved work, never the whole run."""
    import threading

    sync = sync or _sync_to_bucket
    done = threading.Event()

    def loop() -> None:
        while not done.wait(every):
            sync(local, remote)

    threading.Thread(target=loop, daemon=True).start()
    try:
        yield
    finally:
        done.set()
        sync(local, remote)


# RL judge cost per episode: ~5 audit calls plus ~1 judge-only probe call, with
# the conversation's evidence (an upper estimate; the smoke run measured ~$0.00002 per small call).
JUDGE_COST_PER_EPISODE = 0.0008
JUDGE_MARGIN = 2.0


def _config_number(text: str, key: str) -> float | None:
    """A top-level or inline `key: number` from a YAML config (the Modal CLI has no yaml module)."""
    import re

    m = re.search(rf"(?:^|[\s{{,]){key}:\s*([0-9.eE+-]+)", text, re.MULTILINE)
    return float(m.group(1)) if m else None


def judge_projection(config_text: str, max_steps: int = 0) -> tuple[float, float]:
    """(2 x projected judge spend, max_spend) for a GRPO config; raises SystemExit when the
    projection doesn't fit, so a run fails at launch instead of stopping mid-way."""
    cap = _config_number(config_text, "max_spend")
    if cap is None:
        return 0.0, 0.0  # no judge in this config
    steps = max_steps or _config_number(config_text, "max_steps") or 0
    batch = _config_number(config_text, "per_device_train_batch_size") or 1
    accumulation = _config_number(config_text, "gradient_accumulation_steps") or 1
    projected = JUDGE_MARGIN * steps * batch * accumulation * JUDGE_COST_PER_EPISODE
    if projected > cap:
        raise SystemExit(
            f"REFUSED: judge projection ${projected:.2f} ({JUDGE_MARGIN:g}x margin) is over "
            f"max_spend ${cap:g}; raise max_spend or cut steps before launching"
        )
    return projected, cap


def _start_vllm(command: list[str], gpu: str):  # -> subprocess.Popen, imported in the container
    """Start the patched vLLM on one GPU and wait for /health (first start downloads, compiles)."""
    import subprocess
    import urllib.request

    # vLLM runs from its own virtualenv with Halo's patches on its PYTHONPATH, not the trainer's.
    env = {**os.environ, **VLLM_ENV, "CUDA_VISIBLE_DEVICES": gpu}
    server = subprocess.Popen(command, env=env)
    start = time.time()
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup ({server.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=10) as r:  # noqa: S310
                if r.status == 200:
                    break
        except Exception:  # noqa: BLE001 (not up yet)
            pass
        if time.time() - start > VLLM_TIMEOUT:
            server.kill()
            raise TimeoutError("the vLLM server did not come up")
        time.sleep(10)
    print(f"vLLM ready after {time.time() - start:.0f} s", flush=True)
    return server


# The served window bounds a rollout's whole trajectory, and so the training sequence. Unbounded
# (262k), one SFT v2 episode ran to ~150k tokens and the training step ran out of the H200's
# 140 GB (Dec 5). An episode that reaches the window closes on what it earned.
GRPO_MAX_LEN = 32768


@app.function(
    image=grpo_image,
    gpu=GRPO_GPU,
    retries=0,
    volumes={ROOT: volume},
    secrets=[hf_secret, *REWARD_SECRETS],
)
def grpo_job(run: str, config: str, model: str, resume: str | None, max_steps: int = 0) -> None:
    import shutil
    import subprocess

    modal.Dict.from_name(f"halo-grpo-{run}", create_if_missing=True)["up"] = True
    _mkdirs()
    os.environ.update(GRPO_LOCAL_ENV)
    server = _start_vllm([*vllm_command(model), "--max-model-len", str(GRPO_MAX_LEN)], gpu="1")
    os.environ.update({"CUDA_VISIBLE_DEVICES": "0", "VLLM_GROUP_HOST": "127.0.0.1"})
    # Modal can preempt a GPU container and restart the function with the same input (Dec 5):
    # resume from the last checkpoint, or set a checkpoint-less attempt aside.
    resume = resume or restart_point(Path(ROOT, "outputs", run))
    stop = Path(GRPO_LOCAL_ENV["MEMORY_AGENT_JUDGE_TALLY"] + ".stop")
    stop.unlink(missing_ok=True)
    with _synced(f"outputs/{run}", run):
        try:
            cmd = trainer_command(
                run, config, None if model == BASE_MODEL else model, resume, max_steps
            )
            _run_until_stop(cmd, stop)
        finally:
            server.terminate()
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                server.kill()
            tally = Path(GRPO_LOCAL_ENV["MEMORY_AGENT_JUDGE_TALLY"])
            if tally.exists():  # the judge's spend, kept with the run (log it to the ledger)
                shutil.copy(tally, Path(ROOT, "outputs", run, "judge_spend.json"))


@app.function(image=grpo_image, cpu=2, timeout=10 * 60)
def grpo_image_check() -> str:
    """CPU only: the vLLM in grpo_image reports Halo's patch identity (what the trainer checks)."""
    import subprocess

    probe = (
        "import vllm, vllm.envs as e; "
        "print(vllm.__version__, e.environment_variables['VLLM_HALO_PATCHES']())"
    )
    out = subprocess.run(
        [VLLM_PY, "-c", probe],
        env={**os.environ, **VLLM_ENV, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    ray = subprocess.run(  # the trainer's Ray workers, with the GRPO job's temp dir
        [
            "python",
            "-c",
            "import ray; ray.init(num_cpus=1, include_dashboard=False); print('ray ok')",
        ],
        env={**os.environ, **GRPO_LOCAL_ENV},
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    return out.stdout + out.stderr[-2000:] + ray.stdout + ray.stderr[-500:]


# --- MemScore eval of a model served by the patched vLLM (one GPU) -------------------------------

EVAL_GPU = "H100"
EVAL_PRICE = 4.29  # H100 $/h
EVAL_MAX_LEN = 32768  # longest eval call is well under this (Dec 5 teacher rows: p99 ~3k tokens)


LOOKUP_PIP = "model2vec>=0.6,<0.13"  # pyproject.toml's `lookup` extra, for `--lookup v2`


def eval_command(
    model: str, data: str, out: str, seed: int, workers: int, limit: int,
    lookup: str = "original", prompt: str = "v1",
) -> str:  # fmt: skip
    """eval.py against the local vLLM; localhost is not metered (budget.provider_for_url).

    No `--judge`: judge-only probes are judged afterwards from the saved replies (`rejudge.py`), as
    for the baselines, so the GPU job needs no judge key. `lookup`/`prompt` other than the defaults
    are passed on (L15 evaluates on lookup v2 + prompt v2)."""
    extra = ""
    if lookup != "original":
        extra += f" --lookup {lookup}"
    if prompt != "v1":
        extra += f" --prompt {prompt}"
    pip = (
        f"(python -c 'import model2vec' 2>/dev/null || pip install -q '{LOOKUP_PIP}') && "
        if lookup != "original" else ""
    )  # fmt: skip
    return (
        f"{pip}cd {REMOTE_DIR} && python -u eval.py --model {model} "
        f"--base-url http://127.0.0.1:{PORT}/v1 --data {ROOT}/data/eval/{data} "
        f"--seed {seed} --workers {workers} --out {ROOT}/evals/{out} --resume{extra}"
        + (f" --limit {limit}" if limit else "")
    )


@app.function(
    image=grpo_image, gpu=EVAL_GPU, retries=0, volumes={ROOT: volume}, secrets=[hf_secret]
)
def eval_job(
    run: str, model: str, data: str, seeds: str, workers: int, limit: int,
    lookup: str = "original", prompt: str = "v1",
) -> None:  # fmt: skip
    modal.Dict.from_name(f"halo-eval-{run}", create_if_missing=True)["up"] = True
    _mkdirs()
    Path(ROOT, "evals").mkdir(exist_ok=True)
    os.environ.update(GRPO_LOCAL_ENV)
    server = _start_vllm([*vllm_command(model), "--max-model-len", str(EVAL_MAX_LEN)], gpu="0")
    with _synced(f"evals/{run}", f"evals/{run}"):
        try:
            for seed in seeds.split(","):  # one vLLM start for every seed
                start = time.time()
                _sh(eval_command(model, data, f"{run}/seed{seed}", int(seed), workers, limit,
                                 lookup, prompt))  # fmt: skip
                print(f"eval {run} seed {seed}: {time.time() - start:.0f} s", flush=True)
        finally:
            server.terminate()


# --- IFEval regression: base vs a candidate, each served by the eval vLLM -------------------------

IFEVAL_LM_EVAL = "lm-eval[ifeval,api]==0.4.13"  # in a throwaway venv in the job, not the image
IFEVAL_MAX_LEN = 4096  # IFEval prompts are short; generations stop at lm-eval's 1,280 tokens


def ifeval_commands(model: str, out: str, limit: int = 0) -> list[str]:
    """lm-eval through `guardrails.ifeval` against the local vLLM, writing to `out`."""
    for root in (REMOTE_DIR, str(AGENT_DIR)):  # the container's copy, or the Mac's
        if root not in sys.path:
            sys.path.append(root)
    from guardrails.ifeval import lm_eval_args

    cmd = lm_eval_args(
        "openai",
        model,
        out,
        base_url=f"http://127.0.0.1:{PORT}/v1",
        limit=limit or None,
        concurrency=32,
    )
    return ["/opt/lmeval/bin/" + cmd[0], *cmd[1:]]


@app.function(
    image=grpo_image, gpu=EVAL_GPU, retries=0, volumes={ROOT: volume}, secrets=[hf_secret]
)
def ifeval_job(run: str, model: str, limit: int) -> None:
    import subprocess

    modal.Dict.from_name(f"halo-ifeval-{run}", create_if_missing=True)["up"] = True
    _mkdirs()
    _sh(
        f"uv venv /opt/lmeval --python 3.12 && uv pip install --python /opt/lmeval/bin/python "
        f"'{IFEVAL_LM_EVAL}'"
    )
    os.environ.update(GRPO_LOCAL_ENV)
    with _synced(f"evals/{run}", f"evals/{run}"):
        for name, served in (("base", BASE_MODEL), ("candidate", model)):
            out = f"{ROOT}/evals/{run}/{name}"
            if Path(out).exists() and any(Path(out).rglob("samples_ifeval*.jsonl")):
                print(f"ifeval {run}: {name} already done", flush=True)
                continue
            server = _start_vllm(
                [*vllm_command(served), "--max-model-len", str(IFEVAL_MAX_LEN)], gpu="0"
            )
            try:
                start = time.time()
                subprocess.run(ifeval_commands(served, out, limit), cwd=REMOTE_DIR, check=True)
                print(f"ifeval {run} {name}: {time.time() - start:.0f} s", flush=True)
            finally:
                server.terminate()
                server.wait(timeout=120)


# --- L14 general-skills regression: every model in one container, served one at a time ----------

REGRESS_MODELS = {
    "base": BASE_MODEL,
    "sft-v2": f"{ROOT}/outputs/sft-v2/merged",
    "rl-300": f"{ROOT}/outputs/grpo-ab-b/merged-300",
    "sft-v3": f"{ROOT}/outputs/sft-v3/merged",  # trained on HF Jobs, adapter copied here (L15)
    "rl-v2-75": f"{ROOT}/outputs/rl-v2/merged-75",  # RL v2 from SFT v3, HF step 75 merged here (L15)
}
REGRESS_SKILLS = "ifeval,gsm8k,mmlu,bfcl"
REGRESS_DATA = f"{ROOT}/data/regress"  # cached, sampled items (guardrails.regress prepare)


def regress_command(name: str, model: str, out: str, skills: str, limit: int = 0) -> list[str]:
    """`guardrails.regress run` against the local vLLM, IFEval through the job's lm-eval venv."""
    cmd = [
        "python",
        "-u",
        "-m",
        "guardrails.regress",
        "run",
        "--name",
        name,
        "--model",
        model,
        "--base-url",
        f"http://127.0.0.1:{PORT}/v1",
        "--out",
        out,
        "--data",
        REGRESS_DATA,
        "--skills",
        skills,
        "--lm-eval-bin",
        "/opt/lmeval/bin/lm_eval",
    ]
    return cmd + (["--limit", str(limit)] if limit else [])


@app.function(
    image=grpo_image, gpu=EVAL_GPU, retries=0, volumes={ROOT: volume}, secrets=[hf_secret]
)
def regress_job(run: str, models: str, skills: str, limit: int) -> None:
    import subprocess

    sys.path.append(REMOTE_DIR)
    from guardrails.regress import complete

    modal.Dict.from_name(f"halo-regress-{run}", create_if_missing=True)["up"] = True
    _mkdirs()
    if "ifeval" in skills.split(","):
        _sh(
            f"uv venv /opt/lmeval --python 3.12 && uv pip install --python /opt/lmeval/bin/python "
            f"'{IFEVAL_LM_EVAL}'"
        )
    os.environ.update(GRPO_LOCAL_ENV)
    prep = ["python", "-m", "guardrails.regress", "prepare", "--data", REGRESS_DATA]
    subprocess.run([*prep, "--skills", skills], cwd=REMOTE_DIR, check=True)
    with _synced(f"evals/{run}", f"evals/{run}"):
        for name in models.split(","):
            out = f"{ROOT}/evals/{run}/{name}"
            if complete(Path(out), skills.split(","), limit or None):
                print(f"regress {run}: {name} already done", flush=True)
                continue
            server = _start_vllm(
                [*vllm_command(REGRESS_MODELS[name]), "--max-model-len", str(IFEVAL_MAX_LEN)],
                gpu="0",
            )
            try:
                start = time.time()
                cmd = regress_command(name, REGRESS_MODELS[name], out, skills, limit)
                subprocess.run(cmd, cwd=REMOTE_DIR, check=True)
                print(f"regress {run} {name}: {time.time() - start:.0f} s", flush=True)
            finally:
                server.terminate()
                server.wait(timeout=120)
            volume.commit()


# --- the tests that need Halo (skipped on the Mac), in the training image on CPU ----------------


# The reward path; the rest of the suite needs the Mac's extras (datasketch, mcp) and runs there.
CONTAINER_TESTS = [
    "tests/test_halo_env.py",
    "tests/test_reward_judge.py",
    "tests/test_judge.py",
    "tests/test_scoring.py",
]


@app.function(image=train_image, cpu=2, timeout=10 * 60)
def container_tests_job() -> str:
    import subprocess

    out = subprocess.run(
        ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *CONTAINER_TESTS],
        cwd=REMOTE_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    return f"exit {out.returncode}\n" + out.stdout[-6000:] + out.stderr[-2000:]


# --- dry run: configs parse, the SFT rows render, the env builds (CPU, no data, no spend) --------


@app.function(image=train_image, cpu=4, memory=8192, secrets=[hf_secret], timeout=20 * 60)
def dry_run_job() -> dict:
    import dataclasses

    import yaml
    from halo.configs.grpo_environmental import (
        AsyncRolloutConfig,
        EnvironmentalGRPOScriptArguments,
        EnvironmentConfig,
    )
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.data.pipeline.text_rows import build_chat_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.environments.registry import build_environment
    from transformers import AutoTokenizer
    from trl import GRPOConfig, SFTConfig

    sys.path.insert(0, REMOTE_DIR)
    import teacher
    from memory_agent.agents import HeuristicAgent
    from memory_agent.episode import run_episode
    from memory_agent.halo_env import MemoryAgentEnvironment, register
    from memory_agent.schema import load_episodes

    cpu = ["--bf16=false", "--use_cpu=true"]
    report: dict = {}

    def parse(types: tuple, config: str, extra: list[str]) -> tuple:
        parser = HaloArgumentParser(types)
        return parser.parse_dict(parser.load_values([f"{REMOTE_DIR}/{config}", *cpu, *extra]))

    # SFT: the config parses, and a teacher-format row renders with tools under Qwen's template.
    sft_args, sft_cfg, model_args, _ = parse(
        (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments),
        "sft/sft-memory.yaml",
        ["--attn_implementation=sdpa"],
    )
    episode = load_episodes(Path(REMOTE_DIR) / "fixtures" / "episodes.jsonl")[1]
    run = dataclasses.asdict(run_episode(HeuristicAgent(), episode))
    rows = list(teacher.sft_samples(run, "Qwen/Qwen3-4B-Instruct-2507"))
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    process = build_chat_row_processor(
        tok,
        sft_cfg.max_length,
        sft_args.conversation_field,
        tools_field=sft_args.tools_field,
        eos_token_ids=resolve_eos_token_ids(tok),
    )
    outs = [process(row) for row in rows]
    report["sft"] = {
        "rows": len(rows),
        "keys": sorted(outs[0]),
        "tokens": [len(o["input_ids"]) for o in outs],
    }
    print("SFT sample:", tok.decode(process(rows[0])["input_ids"])[:1500], flush=True)

    # GRPO: both configs parse, and the env (judge included) builds from each.
    register()
    os.environ.setdefault("OPENROUTER_API_KEY", "dry-run-not-a-key")  # nothing is called
    for config in ("grpo/grpo-smoke.yaml", "grpo/grpo-main.yaml"):
        _, env_cfg, async_cfg, grpo_cfg, _, _ = parse(
            (
                EnvironmentalGRPOScriptArguments,
                EnvironmentConfig,
                AsyncRolloutConfig,
                GRPOConfig,
                ModelArguments,
                ParallelismArguments,
            ),
            config,
            [f"--output_dir={ROOT}/tmp/dry"],
        )
        env = build_environment(env_cfg.environment_type, env_cfg.to_env_config())
        assert isinstance(env, MemoryAgentEnvironment)
        report[config] = {
            "max_steps": grpo_cfg.max_steps,
            "num_generations": grpo_cfg.num_generations,
            "judge": None if env.judge is None else env.judge.judge.name,
            "judge_cap": None if env.judge is None else env.judge.max_spend,
            "rollout_max_tokens": async_cfg.rollout_max_tokens,
        }
    yaml.safe_dump(report, sys.stdout, sort_keys=False)
    return report


# --- local entrypoints ---------------------------------------------------------------------------


def _guard(cost: float) -> None:
    sys.path.insert(0, str(AGENT_DIR))
    import budget

    if not budget.guard("modal", cost, budget.load_env(), purpose="training"):
        raise SystemExit(1)


@app.local_entrypoint()
def dry_run() -> None:
    dry_run_job.remote()


@app.local_entrypoint()
def check_grpo_image() -> None:
    print(grpo_image_check.remote())


@app.local_entrypoint()
def sft(run: str, hours: float, config: str = "sft/sft-memory.yaml", resume: str = "") -> None:
    _guard(round(GPU_PRICE * hours, 2))
    state = modal.Dict.from_name(f"halo-sft-{run}", create_if_missing=True)
    state.clear()
    call = sft_job.with_options(timeout=int(hours * 3600)).spawn(run, config, resume or None)
    try:
        if not wait_for(state, ("up",), START_TIMEOUT):
            alert(f"SFT {run}: container not up after {START_TIMEOUT // 60} min; cancelled.")
            raise SystemExit(2)
        call.get()
    except SystemExit:
        raise
    except Exception as e:
        alert(f"SFT {run} failed: {type(e).__name__}: {e}")
        raise
    finally:
        call.cancel()


@app.local_entrypoint()
def merge(run: str, step: int = 0) -> None:
    _guard(round(GPU_PRICE * 40 / 60, 2))
    merge_job.remote(run, step)


@app.local_entrypoint()
def grpo(
    run: str,
    config: str,
    hours: float,
    model: str = BASE_MODEL,
    resume: str = "",
    max_steps: int = 0,
) -> None:
    projected, cap = judge_projection((AGENT_DIR / config).read_text(), max_steps)
    if cap:
        print(f"OK: judge projection ${projected:.2f} (2x margin) <= max_spend ${cap:g}")
    _guard(round(GRPO_PRICE * hours, 2))
    state = modal.Dict.from_name(f"halo-grpo-{run}", create_if_missing=True)
    state.clear()
    call = grpo_job.with_options(timeout=int(hours * 3600)).spawn(
        run, config, model, resume or None, max_steps
    )
    try:
        if not wait_for(state, ("up",), START_TIMEOUT):
            alert(f"GRPO {run}: container not up after {START_TIMEOUT // 60} min; cancelled.")
            raise SystemExit(2)
        print(f"GRPO {run}: container up", flush=True)
        call.get()
        print(f"GRPO {run}: done; checkpoints in {CKPT_BUCKET}/{run}", flush=True)
    except SystemExit:
        raise
    except Exception as e:
        alert(f"GRPO {run} failed: {type(e).__name__}: {e}")
        raise
    finally:
        call.cancel()


@app.local_entrypoint()
def evaluate(
    run: str,
    hours: float,
    model: str = BASE_MODEL,
    data: str = "episodes_dev.jsonl",
    seeds: str = "0",
    workers: int = 16,
    limit: int = 0,
    lookup: str = "original",
    prompt: str = "v1",
) -> None:
    """MemScore of `model` (HF id or a volume path such as /mnt/halo/outputs/<run>/merged) on
    /mnt/halo/data/eval/<data>, one run per seed in `seeds` (e.g. "0,1,2"); results in
    /mnt/halo/evals/<run>/seed<n>. Resumes a partial run."""
    _guard(round(EVAL_PRICE * hours, 2))
    state = modal.Dict.from_name(f"halo-eval-{run}", create_if_missing=True)
    state.clear()
    call = eval_job.with_options(timeout=int(hours * 3600)).spawn(
        run, model, data, seeds, workers, limit, lookup, prompt
    )
    try:
        if not wait_for(state, ("up",), START_TIMEOUT):
            alert(f"eval {run}: container not up after {START_TIMEOUT // 60} min; cancelled.")
            raise SystemExit(2)
        print(f"eval {run}: container up", flush=True)
        call.get()
        print(f"eval {run}: done; results in {ROOT}/evals/{run}", flush=True)
    except SystemExit:
        raise
    except Exception as e:
        alert(f"eval {run} failed: {type(e).__name__}: {e}")
        raise
    finally:
        call.cancel()


@app.local_entrypoint()
def ifeval(run: str, hours: float = 1.0, model: str = "", limit: int = 0) -> None:
    """IFEval, base vs `model` (a volume path such as /mnt/halo/outputs/<run>/merged-300), into
    /mnt/halo/evals/<run>/{base,candidate}; compare locally with `python -m guardrails.ifeval
    compare --out <downloaded run>`. Skips a model whose samples are already there."""
    if not model:
        raise SystemExit("--model is required")
    _guard(round(EVAL_PRICE * hours, 2))
    state = modal.Dict.from_name(f"halo-ifeval-{run}", create_if_missing=True)
    state.clear()
    call = ifeval_job.with_options(timeout=int(hours * 3600)).spawn(run, model, limit)
    try:
        if not wait_for(state, ("up",), START_TIMEOUT):
            alert(f"ifeval {run}: container not up after {START_TIMEOUT // 60} min; cancelled.")
            raise SystemExit(2)
        print(f"ifeval {run}: container up", flush=True)
        call.get()
        print(f"ifeval {run}: done; results in {ROOT}/evals/{run}", flush=True)
    except SystemExit:
        raise
    except Exception as e:
        alert(f"ifeval {run} failed: {type(e).__name__}: {e}")
        raise
    finally:
        call.cancel()


@app.local_entrypoint()
def regress(
    run: str,
    hours: float = 1.25,
    models: str = ",".join(REGRESS_MODELS),
    skills: str = REGRESS_SKILLS,
    limit: int = 0,
) -> None:
    """L14: the general-skills suite (guardrails.regress) on each of `models` (names in
    REGRESS_MODELS), into /mnt/halo/evals/<run>/<name>; skips a model already complete. Compare
    locally after `modal volume get`: `python -m guardrails.regress compare --base ... --candidate`.
    """
    unknown = [m for m in models.split(",") if m not in REGRESS_MODELS]
    if unknown:
        raise SystemExit(f"unknown model {unknown}; choose from {list(REGRESS_MODELS)}")
    _guard(round(EVAL_PRICE * hours, 2))
    state = modal.Dict.from_name(f"halo-regress-{run}", create_if_missing=True)
    state.clear()
    call = regress_job.with_options(timeout=int(hours * 3600)).spawn(run, models, skills, limit)
    try:
        if not wait_for(state, ("up",), START_TIMEOUT):
            alert(f"regress {run}: container not up after {START_TIMEOUT // 60} min; cancelled.")
            raise SystemExit(2)
        print(f"regress {run}: container up", flush=True)
        call.get()
        print(f"regress {run}: done; results in {ROOT}/evals/{run}", flush=True)
    except SystemExit:
        raise
    except Exception as e:
        alert(f"regress {run} failed: {type(e).__name__}: {e}")
        raise
    finally:
        call.cancel()


@app.local_entrypoint()
def container_tests() -> None:
    """CPU, no data, cents: the reward-path tests where Halo imports (`test_halo_env.py` runs)."""
    print(container_tests_job.remote())
