"""Halo quickstart on Modal (issue #14): a short Qwen3-4B LoRA SFT on 1x H100.

Proves the Halo 1.3.0 image runs on Modal with our secrets and volume, and caches the image for
later runs. Kept tiny on purpose: 2,000 UltraChat rows, 20 optimizer steps, no eval, a hard
15-minute function timeout.

Run from ``memory-agent/`` (the budget guard runs first and refuses past the Modal threshold):

    uv run --no-sync python budget.py guard modal --cost 3 && modal run modal/quickstart.py
"""

from __future__ import annotations

from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
TIMEOUT_S = 15 * 60

app = modal.App("halo-quickstart")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    retries=0,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=TIMEOUT_S,
)
def quickstart() -> dict:
    import os
    import time

    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    start = time.time()
    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=Path("/mnt/halo/checkpoints/quickstart-qwen3-4b-lora"),
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:2000]",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="max_steps", value=20),
            wh.ConfigEntry(key="max_length", value=4096),
            wh.ConfigEntry(key="packing", value=True),
            wh.ConfigEntry(key="eval_strategy", value="no"),
            wh.ConfigEntry(key="save_strategy", value="no"),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.sft(cfg)
    volume.commit()
    return {"returncode": result.returncode, "seconds": round(time.time() - start)}


def _guard(cost: float) -> None:
    """The budget guard, inside the entrypoint, so no launch can skip it."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import budget

    if not budget.guard("modal", cost, budget.load_env(), purpose="training"):
        raise SystemExit(1)


@app.local_entrypoint()
def main() -> None:
    _guard(round(4.29 * TIMEOUT_S / 3600, 2))  # an H100 for the whole timeout
    out = quickstart.remote()
    print(f"quickstart: {out}")
    if out["returncode"] != 0:
        raise SystemExit(out["returncode"])
