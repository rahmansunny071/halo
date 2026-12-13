"""One rollout of base Qwen3-4B through the Halo memory environment on Modal (issue #6).

Two containers, both with hard timeouts:
- ``serve``: vLLM in Halo's pinned rollout-server image on 1x L40S, behind a one-off random API key
  (the URL is reachable from outside, so the key is what keeps it ours);
- ``rollout``: CPU, in the Halo training image; it registers ``memory_agent`` and runs Halo's own
  ``eval_env.py`` on the hand-written fixture episodes against that server.

Run from ``memory-agent/`` (the budget guard runs first):

    uv run --no-sync python budget.py guard modal --cost 1.5 && modal run modal/rollout.py
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

import modal

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
AGENT_DIR = Path(__file__).resolve().parents[1]
REMOTE_DIR = "/opt/memory-agent"
PORT = 8000

app = modal.App("halo-memory-rollout")

# A fresh key per `modal run`: set locally, shipped to both containers as a secret.
KEY = os.environ.get("ROLLOUT_API_KEY") or secrets.token_urlsafe(24)
os.environ["ROLLOUT_API_KEY"] = KEY
key_secret = modal.Secret.from_dict({"ROLLOUT_API_KEY": KEY})

vllm_image = (
    modal.Image.from_registry(
        VLLM_IMAGE,
        # The vLLM base image has python3 but no `python`, which Modal's runtime looks for.
        setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'],
    )
    # Modal's runtime needs packages the vLLM image lacks; --no-deps keeps vLLM's own pins.
    .run_commands(
        "python -m pip install --no-cache-dir --no-deps "
        "grpclib==0.4.8 h2==4.2.0 hpack==4.1.0 hyperframe==6.1.0 cbor2==5.7.0"
    )
    .entrypoint([])
).env({"HF_HOME": "/mnt/halo/hf"})
train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": f"/workspace:{REMOTE_DIR}", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(
        AGENT_DIR,
        REMOTE_DIR,
        ignore=["**/.venv/**", "**/__pycache__/**", "splits/**", "**/.pytest_cache/**"],
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=vllm_image,
    gpu="L40S",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), key_secret],
    timeout=20 * 60,
    scaledown_window=60,
    max_containers=1,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=12 * 60)
def serve() -> None:
    import subprocess

    cmd = [
        "vllm",
        "serve",
        MODEL,
        "--port",
        str(PORT),
        "--host",
        "0.0.0.0",
        "--api-key",
        os.environ["ROLLOUT_API_KEY"],
        "--max-model-len",
        "32768",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--enable-prefix-caching",
    ]
    subprocess.Popen(cmd)


WRAPPER = """
import sys
sys.argv[0] = "eval_env.py"
from memory_agent.halo_env import register
register()
from scripts.environments.inference.eval_env import main
main()
"""


def _wait_ready(base_url: str, limit_s: int = 12 * 60) -> None:
    """Poll the server (cold start pulls the image and the weights) before any episode starts."""
    import time
    import urllib.request

    req = urllib.request.Request(
        f"{base_url}/v1/models",
        headers={"Authorization": f"Bearer {os.environ['ROLLOUT_API_KEY']}"},
    )
    start = time.time()
    while time.time() - start < limit_s:
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (our own server)
                if r.status == 200:
                    print(f"vLLM ready after {time.time() - start:.0f} s", flush=True)
                    return
        except Exception:  # noqa: BLE001 (not up yet: 404/502/timeout while it starts)
            time.sleep(10)
    raise TimeoutError("vLLM did not come up in time")


@app.function(image=train_image, cpu=2, memory=4096, secrets=[key_secret], timeout=20 * 60)
def rollout(base_url: str) -> dict:
    import json
    import subprocess

    from memory_agent.halo_env import dataset_row
    from memory_agent.schema import load_episodes

    work = Path("/tmp/rollout")
    work.mkdir(parents=True, exist_ok=True)
    data = work / "episodes.jsonl"
    episodes = load_episodes(Path(REMOTE_DIR) / "fixtures" / "episodes.jsonl")
    data.write_text("".join(json.dumps(dataset_row(e)) + "\n" for e in episodes))
    out = work / "results.json"
    traj = work / "trajectories.jsonl"
    _wait_ready(base_url)
    cmd = [
        "python",
        "-c",
        WRAPPER,
        "--env_type",
        "memory_agent",
        "--dataset",
        str(data),
        "--split",
        "train",
        "--prompt_field",
        "prompt",
        "--context_fields",
        "episode",
        "--base_url",
        f"{base_url}/v1",
        "--model",
        MODEL,
        "--num_examples",
        "0",
        "--temperature",
        "0.7",
        "--max_tokens",
        "2048",
        "--max_workers",
        "8",
        "--output_path",
        str(out),
        "--save_trajectories",
        str(traj),
    ]
    env = {**os.environ, "VLLM_API_KEY": os.environ["ROLLOUT_API_KEY"]}
    proc = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True, env=env)
    tail = (proc.stdout + proc.stderr)[-6000:]
    result = json.loads(out.read_text()) if out.exists() else None
    return {
        "returncode": proc.returncode,
        "log_tail": tail,
        "results": result,
        "trajectories": traj.read_text() if traj.exists() else None,
    }


def _guard(cost: float) -> None:
    """The budget guard, inside the entrypoint, so no launch can skip it."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import budget

    if not budget.guard("modal", cost, budget.load_env(), purpose="training"):
        raise SystemExit(1)


@app.local_entrypoint()
def main() -> None:
    import json

    _guard(1.5)  # an L40S and a CPU container for their 20-minute timeouts

    url = serve.get_web_url()
    print(f"vLLM at {url} (key-protected)")
    out = rollout.remote(url)
    print(out["log_tail"])
    run_dir = Path(os.environ.get("ROLLOUT_OUT", "/tmp/halo-rollout"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "rollout.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"rollout: returncode {out['returncode']}; saved to {run_dir / 'rollout.json'}")
    if out["returncode"] != 0:
        raise SystemExit(out["returncode"])
