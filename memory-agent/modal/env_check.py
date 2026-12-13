"""Run the Halo-environment tests inside the Halo 1.3.0 image, on a Modal CPU container (issue #6).

Halo imports only inside its image, so `tests/test_halo_env.py` is skipped on the Mac and runs
here. CPU only, a few cents. Run from ``memory-agent/``:

    uv run --no-sync python budget.py guard modal --cost 0.5 && modal run modal/env_check.py
"""

from __future__ import annotations

from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
AGENT_DIR = Path(__file__).resolve().parents[1]
REMOTE_DIR = "/opt/memory-agent"

app = modal.App("halo-memory-env-check")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install 'pytest>=8'")
    .env({"PYTHONPATH": f"/workspace:{REMOTE_DIR}", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(
        AGENT_DIR,
        REMOTE_DIR,
        ignore=["**/.venv/**", "**/__pycache__/**", "splits/**", "**/.pytest_cache/**"],
    )
)


@app.function(image=image, cpu=2, memory=4096, timeout=10 * 60)
def check() -> int:
    import subprocess

    tests = ["tests/test_halo_env.py", "tests/test_store.py"]
    return subprocess.run(
        ["python", "-m", "pytest", "-q", "-rs", *tests], cwd=REMOTE_DIR
    ).returncode


@app.local_entrypoint()
def main() -> None:
    code = check.remote()
    print(f"env_check: pytest exit {code}")
    if code != 0:
        raise SystemExit(code)
