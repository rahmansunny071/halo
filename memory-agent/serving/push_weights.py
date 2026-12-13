"""Copy a merged checkpoint from the `halo-runs` Modal volume to a private HF model repo.

Every host we serve from (an HF Inference Endpoint, Baseten) pulls the weights from HF, so each
model the demo serves goes up once with this, on a cheap CPU container next to the volume:

    modal run serving/push_weights.py --run sft-v1 --repo Sajjadur/memory-agent-qwen3-4b-sft-v1
    modal run serving/push_weights.py --run grpo-ab-b --merged merged-300 \
        --repo Sajjadur/memory-agent-qwen3-4b-rl300 --card serving/cards/rl300.md

The repo is created private; making it public is a separate, reviewed step.
"""

from pathlib import Path

import modal

app = modal.App("halo-push-weights")
volume = modal.Volume.from_name("halo-runs", version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.0")


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=40 * 60,
)
def push(run: str, repo: str, merged: str = "merged", card: str = "") -> str:
    from huggingface_hub import HfApi  # noqa: PLC0415  (installed in the container image only)

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    commit = api.upload_folder(
        folder_path=f"/mnt/halo/outputs/{run}/{merged}",
        repo_id=repo,
        repo_type="model",
        commit_message=f"merged weights of {run}/{merged}",
        ignore_patterns=["README.md"],  # the trainer's stub card; ours goes up below
    )
    if card:
        api.upload_file(
            path_or_fileobj=card.encode(),
            path_in_repo="README.md",
            repo_id=repo,
            commit_message="model card (draft, private)",
        )
    return str(commit)


@app.local_entrypoint()
def main(run: str, repo: str, merged: str = "merged", card: str = "") -> None:
    text = Path(card).read_text() if card else ""
    print(push.remote(run, repo, merged, text))
