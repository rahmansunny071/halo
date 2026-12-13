"""The demo's HF Inference Endpoint: vLLM serving the trained model, one L4, scale to zero.

    uv run --with "huggingface_hub>=1.0" python serving/hf_endpoint/endpoint.py create
                                    # (each command; refused by the budget guard past the cap)
    ... endpoint.py status
    ... endpoint.py pause      # stops billing until `resume`
    ... endpoint.py resume
    ... endpoint.py meter      # while the demo runs: logs uptime spend, pauses at the cap

Run from memory-agent/. The token comes from HF_ENDPOINTS_TOKEN or HF_TOKEN in halo-private/.env
and needs the inference-endpoints write permission. The flags match serving/baseten (the Modal
eval's vLLM flags), so the hosted model answers the way the eval scored it. To serve another
checkpoint, change MODEL_REPO and run `update`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import budget  # noqa: E402

# Private; serving/push_weights.py puts it there.
MODEL_REPO = "Sajjadur/memory-agent-qwen3-4b-rl300"
NAME = "memory-agent-demo"
SERVED_NAME = "memory-agent"
VLLM_IMAGE = "vllm/vllm-openai:v0.32.0"  # the vLLM of the Modal training and eval runs
# One L4 (24 GB): bf16 4B plus a 16k KV cache. $0.80/h on aws us-east-1 and gcp us-east4 alike
# (HF's provider catalog, Dec 6); aws was picked for its L4 being "available" in more regions.
VENDOR, REGION, INSTANCE_TYPE, INSTANCE_SIZE = "aws", "us-east-1", "nvidia-l4", "x1"
PRICE_PER_HOUR = 0.80
SCALE_TO_ZERO_MINUTES = 15
BILLED_STATES = {"initializing", "pending", "running", "updating"}
VLLM_ARGS = [
    "--served-model-name",
    SERVED_NAME,
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "16384",
    "--gpu-memory-utilization",
    "0.90",
    "--enable-prefix-caching",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "hermes",
]


def api() -> HfApi:
    env = budget.load_env()
    token = (
        os.environ.get("HF_ENDPOINTS_TOKEN") or env.get("HF_ENDPOINTS_TOKEN") or env.get("HF_TOKEN")
    )
    return HfApi(token=token)


def create(hf: HfApi) -> None:
    # A cold start plus an hour of demo is the most one session should need.
    if not budget.guard("hf", PRICE_PER_HOUR * 1.25, budget.load_env(), purpose="serving"):
        raise SystemExit(1)
    endpoint = hf.create_inference_endpoint(
        NAME,
        repository=MODEL_REPO,
        framework="pytorch",
        task="text-generation",
        accelerator="gpu",
        vendor=VENDOR,
        region=REGION,
        instance_type=INSTANCE_TYPE,
        instance_size=INSTANCE_SIZE,
        min_replica=0,
        max_replica=1,
        scale_to_zero_timeout=SCALE_TO_ZERO_MINUTES,
        custom_image={"vLLM": {"url": VLLM_IMAGE, "port": 8000, "health_route": "/health"}},
        container_args=VLLM_ARGS,
        env={"VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"},
        type="protected",  # any valid HF token of the account; the demo's proxy holds one
    )
    print(f"created {endpoint.name}: {endpoint.status}; base URL {base_url(endpoint)}")


def base_url(endpoint) -> str:
    return f"{endpoint.url}/v1" if endpoint.url else "(none until it first runs)"


def status(hf: HfApi) -> None:
    e = hf.get_inference_endpoint(NAME)
    print(f"{e.name}: {e.status}  model {e.repository}  base URL {base_url(e)}")
    used = budget.ledger_spend("hf", "serving")
    room, why = budget.headroom("hf", "serving", budget.spent("hf", budget.load_env())[0])
    print(f"hf serving spend logged: ${used:.2f}; room ${max(room, 0):.2f} ({why})")


def meter(hf: HfApi, every: int = 60) -> None:
    """Log PRICE_PER_HOUR for each billed minute; pause the endpoint when the cap is reached."""
    env = budget.load_env()
    while True:
        e = hf.get_inference_endpoint(NAME)
        if e.status in BILLED_STATES:
            cost = PRICE_PER_HOUR * every / 3600
            budget.record("hf", cost, f"{NAME} {e.status}", "serving")
            room, why = budget.headroom("hf", "serving", budget.spent("hf", env)[0])
            if room <= 0:
                e.pause()
                print(f"paused {NAME}: no room left under the {why}")
                return
        print(f"{time.strftime('%H:%M:%S')} {e.status}", flush=True)
        time.sleep(every)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=["create", "status", "pause", "resume", "update", "meter"])
    cmd = p.parse_args().command
    hf = api()
    if cmd == "create":
        create(hf)
    elif cmd == "status":
        status(hf)
    elif cmd == "pause":
        print(hf.pause_inference_endpoint(NAME).status)
    elif cmd == "resume":
        if not budget.guard("hf", PRICE_PER_HOUR, budget.load_env(), purpose="serving"):
            raise SystemExit(1)
        print(hf.resume_inference_endpoint(NAME).status)
    elif cmd == "update":
        print(hf.update_inference_endpoint(NAME, repository=MODEL_REPO).status)
    else:
        meter(hf)


if __name__ == "__main__":
    main()
