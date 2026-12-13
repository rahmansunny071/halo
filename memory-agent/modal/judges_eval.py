"""The judges' eval_command, run as they would: `bash memory-agent/run_eval.sh` inside Halo's
vLLM image (`halo:vllm-0.32.0-1.3.0`) on one H100. A thin entrypoint: the command in the container
is the wrapper itself; this file only provides the GPU, the repo, the test split and the judge key.

Run from ``memory-agent/``:

    modal run modal/judges_eval.py::probe                         # CPU, cents: what the image has
    modal run modal/judges_eval.py::run --name base --model Qwen/Qwen3-4B-Instruct-2507 --minutes 14
    modal run modal/judges_eval.py::run --name memento --model /mnt/halo/outputs/rl-v2/merged-75

`--minutes` is the container's hard timeout (the spend cap: H100 at $4.29/h). The wrapper writes to
its default results folder (`$TMPDIR/memory-agent-eval/...`, outside the repo); the job copies it to
/mnt/halo/evals/judges-<name>/ afterwards and prints the result block.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
AGENT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = "/workspace/halo"  # the judges' checkout: the wrapper is memory-agent/run_eval.sh in it
ROOT = "/mnt/halo"
TEST_DATA = f"{ROOT}/data/eval/episodes_test.jsonl"  # TEST_DATASET_REPO is not public yet
START_TIMEOUT = 10 * 60  # a container not up by then is cancelled (a crash loop never runs the body)
STATE = "halo-judges-eval"  # modal.Dict: each container marks itself up
GPU_PRICE = 4.29  # $/h for an H100, `modal billing rates`, Dec 4 2026

app = modal.App("halo-judges-eval")
volume = modal.Volume.from_name("halo-runs", version=2)
# Two shims let Modal's own runtime start in this image; neither changes what the wrapper runs:
# - Modal looks for the interpreter as `python`; the image has only `python3` (same binary).
# - The image's PYTHONPATH carries Halo's vLLM `sitecustomize.py`, which shadows the one Modal mounts
#   (its only job: append /__modal/deps, Modal's client dependencies, to sys.path), so the runtime
#   died on `import grpclib`. A .pth file does the same append, after the
#   image's own packages, and only where that folder exists.
MODAL_DEPS_PTH = (
    "import os, sys; os.path.isdir('/__modal/deps') and '/__modal/deps' not in sys.path"
    " and sys.path.append('/__modal/deps')"
)
image = (
    modal.Image.from_registry(
        VLLM_IMAGE,
        setup_dockerfile_commands=[
            'RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python'
        ],
    )
    .entrypoint([])  # the image's entrypoint is `vllm serve`; the wrapper starts it itself
    .run_commands(
        'echo "%s" > "$(python3 -c \'import site; print(site.getsitepackages()[0])\')/modal_deps.pth"'
        % MODAL_DEPS_PTH
    )
    .add_local_dir(
        AGENT_DIR,
        f"{REPO_DIR}/memory-agent",
        ignore=["**/.venv/**", "**/__pycache__/**", "**/.pytest_cache/**", "demo-app/**",
                "tmp-results/**", "reports/**"],
    )  # fmt: skip
)
# The judge key; HF_TOKEN only while Sajjadur/Qwen3-4B-Memento is private (the judges get it public).
secrets = [modal.Secret.from_name("openrouter-secret"), modal.Secret.from_name("huggingface-secret")]


@app.function(image=image, cpu=1, timeout=5 * 60, retries=0)
def probe_job() -> str:
    modal.Dict.from_name(STATE, create_if_missing=True)["probe"] = True
    cmd = (
        "set -x; id; echo PATH=$PATH; echo PYTHONPATH=${PYTHONPATH:-}; echo TMPDIR=${TMPDIR:-}; "
        "echo HF_HOME=${HF_HOME:-}; command -v python3 vllm curl pip docker; ls /opt; "
        "python3 --version; python3 -c 'import pydantic, openai; print(pydantic.VERSION, openai.__version__)'; "
        "python3 -c 'import model2vec' ; python3 -m pip --version; "
        "python3 -c 'import sys; print(sys.path)'; "
        "python3 -c 'import vllm; print(\"vllm\", vllm.__version__)'; "
        f"bash {REPO_DIR}/memory-agent/run_eval.sh --model org/m --seed 0 --data "
        f"{REPO_DIR}/memory-agent/fixtures/episodes.jsonl --dry-run"
    )  # fmt: skip
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    return p.stdout + p.stderr


@app.function(image=image, gpu="H100", volumes={ROOT: volume}, secrets=secrets, retries=0)
def run_job(name: str, model: str, seed: int) -> str:
    modal.Dict.from_name(STATE, create_if_missing=True)[name] = True
    start = time.time()
    cmd = ["bash", f"{REPO_DIR}/memory-agent/run_eval.sh", "--model", model, "--seed", str(seed),
           "--judge", "auto", "--data", TEST_DATA]  # fmt: skip
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True)
    minutes = (time.time() - start) / 60
    log = proc.stdout + "\n--- stderr ---\n" + proc.stderr
    safe = model.replace("/", "_").replace(":", "_")
    out = Path(f"/tmp/memory-agent-eval/{safe}/seed{seed}")
    dest = Path(ROOT, "evals", f"judges-{name}", f"seed{seed}")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "wrapper.log").write_text(log)
    if out.exists():
        subprocess.run(["bash", "-c", f"cp -r {out}/*.json {out}/*.jsonl {out}/*.log {dest}/ 2>/dev/null"])
    volume.commit()
    tail = "\n".join(log.splitlines()[-60:])
    return f"exit {proc.returncode}, {minutes:.1f} min in the container\n{tail}"


def _watched(call, key: str, state) -> str:
    """The call's result; cancels it if its container is not up within START_TIMEOUT."""
    start = time.time()
    while key not in state:
        if time.time() - start > START_TIMEOUT:
            call.cancel()
            raise SystemExit(f"{key}: container not up after {START_TIMEOUT // 60} min; cancelled")
        time.sleep(5)
    print(f"{key}: container up after {time.time() - start:.0f} s", flush=True)
    try:
        return call.get()
    finally:
        call.cancel()


@app.local_entrypoint()
def probe() -> None:
    state = modal.Dict.from_name(STATE, create_if_missing=True)
    state.clear()
    print(_watched(probe_job.spawn(), "probe", state))


@app.local_entrypoint()
def run(name: str, model: str, seed: int = 0, minutes: float = 14) -> None:
    sys.path.insert(0, str(AGENT_DIR))
    import budget

    cost = round(GPU_PRICE * minutes / 60, 2)
    if not budget.guard("modal", cost, budget.load_env(), purpose="final-eval"):
        raise SystemExit(1)
    state = modal.Dict.from_name(STATE, create_if_missing=True)
    state.clear()
    call = run_job.with_options(timeout=int(minutes * 60)).spawn(name, model, seed)
    print(_watched(call, name, state))
