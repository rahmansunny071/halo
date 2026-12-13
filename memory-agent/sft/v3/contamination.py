"""Contamination check for SFT v3's general rows: no prompt may overlap what we evaluate on.

The index holds every eval text the general rows could leak into: the L14 regress items (IFEval's
541 prompts, all 1,319 GSM8K test questions, not only the 500 we draw, and the MMLU and BFCL items
`guardrails.regress` builds) and the MemScore test and dev episodes (questions and session turns).
A prompt is contaminated when its normalized text equals an eval text, or when it shares any
13-word window with one (the n-gram rule of the GPT-3 / Llama decontamination reports).

    python -m sft.v3.contamination index --memops DIR --regress-data DIR --out index.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

N = 13
MEMOPS_SPLITS = ("test", "dev", "test_anchor", "dev_anchor", "benchmark")


def normalize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _h(s: str) -> str:
    return hashlib.blake2b(s.encode(), digest_size=8).hexdigest()


def grams(text: str, n: int = N) -> set[str]:
    w = normalize(text)
    if len(w) < n:
        return set()
    return {_h(" ".join(w[i : i + n])) for i in range(len(w) - n + 1)}


class Index:
    def __init__(self) -> None:
        self.exact: set[str] = set()
        self.grams: set[str] = set()
        self.sources: dict[str, int] = {}

    def add(self, source: str, texts: Iterable[str]) -> None:
        count = 0
        for t in texts:
            if not t or not t.strip():
                continue
            self.exact.add(_h(" ".join(normalize(t))))
            self.grams |= grams(t)
            count += 1
        self.sources[source] = self.sources.get(source, 0) + count

    def hit(self, text: str) -> bool:
        return _h(" ".join(normalize(text))) in self.exact or not grams(text).isdisjoint(self.grams)

    def save(self, path: Path) -> None:
        data = {"n": N, "sources": self.sources, "exact": sorted(self.exact),
                "grams": sorted(self.grams)}  # fmt: skip
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: Path) -> Index:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if data["n"] != N:
            raise ValueError(f"{path} was built with n={data['n']}, not {N}")
        idx = cls()
        idx.exact, idx.grams, idx.sources = set(data["exact"]), set(data["grams"]), data["sources"]
        return idx


def episode_texts(path: Path) -> Iterable[str]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ep = json.loads(line)
            for s in ep.get("sessions", []):
                for t in s.get("turns", []):
                    yield t.get("text", "")
            for p in ep.get("probes", []):
                yield p.get("question", "")


def regress_texts(skill: str, data: Path) -> list[str]:
    """The L14 items of one skill (built and cached by guardrails.regress, from the Hub)."""
    from guardrails import regress  # noqa: PLC0415

    items = regress.load_items(skill, data)
    if skill == "gsm8k":
        return [it["question"] for it in items]
    if skill == "mmlu":
        return [it["question"] for it in items]
    return [json.dumps(it.get("question", it), ensure_ascii=False) for it in items]


def hub_texts(cache: Path) -> dict[str, list[str]]:
    """IFEval's 541 prompts and every GSM8K test question, straight from the Hub."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    ife = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset",
                          cache_dir=str(cache))  # fmt: skip
    gsm = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet",
                          repo_type="dataset", cache_dir=str(cache))  # fmt: skip
    with open(ife, encoding="utf-8") as f:
        ifeval = [json.loads(line)["prompt"] for line in f if line.strip()]
    return {"ifeval": ifeval, "gsm8k-test": [r["question"] for r in pq.read_table(gsm).to_pylist()]}


def build(memops: Path, regress_data: Path | None, cache: Path) -> Index:
    idx = Index()
    for name, texts in hub_texts(cache).items():
        idx.add(name, texts)
    if regress_data is not None:
        for skill in ("mmlu", "bfcl"):
            idx.add(f"l14-{skill}", regress_texts(skill, regress_data))
    for split in MEMOPS_SPLITS:
        path = memops / f"episodes_{split}.jsonl"
        if path.exists():
            idx.add(f"memscore-{split}", episode_texts(path))
    return idx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=("index",))
    ap.add_argument("--memops", type=Path, required=True, help="data/memops-v1.1 (test, dev)")
    ap.add_argument("--regress-data", type=Path, default=None, help="guardrails.regress --data")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "halo-l15")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    idx = build(args.memops, args.regress_data, args.cache)
    idx.save(args.out)
    print(json.dumps({"sources": idx.sources, "grams": len(idx.grams)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
