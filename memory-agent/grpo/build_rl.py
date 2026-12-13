"""RL dataset for GRPO on lookup v2: `python grpo/build_rl.py --train EPISODES --out train.jsonl`.

One row per train episode, `halo_env.dataset_row()`'s shape (the episode id as `prompt`, the
episode JSON under `episode`), so the rows are those of rl-v1.1. Lookup v2 is not in the rows: it
is the environment's `lookup: v2` (grpo/grpo-v3.yaml), so the same file serves either search.
Refuses any episode outside the train split. Built without Halo (the env module imports it), and
checked against `schema.Episode` so the env can load every row.

Proposed private HF dataset repo: `Sajjadur/memory-agent-rl-v3`, mounted by
`hfjobs/launch.py grpo --dataset hf://datasets/Sajjadur/memory-agent-rl-v3` at /mnt/halo/data/rl.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from memory_agent.schema import Episode  # noqa: E402

EPISODE_FIELD = "episode"  # memory_agent.halo_env.EPISODE_FIELD
REPO = "Sajjadur/memory-agent-rl-v3"


def dataset_row(episode: Episode) -> dict[str, str]:
    return {"prompt": episode.id, EPISODE_FIELD: json.dumps(episode.model_dump(mode="json"))}


def build(train: Path, out: Path) -> int:
    rows = []
    with open(train, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ep = Episode.model_validate_json(line)
            if ep.split != "train":
                raise SystemExit(f"{ep.id} is in split {ep.split!r}, not train")
            rows.append(dataset_row(ep))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path, required=True, help="memops episodes_train.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    n = build(args.train, args.out)
    print(f"{n} rows -> {args.out} (proposed private repo: {REPO})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
