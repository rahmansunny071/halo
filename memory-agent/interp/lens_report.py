"""Runs the lens, weight patching and attribution over checkpoints and reduces them to tables.

Readouts are written one JSONL per checkpoint (`lens/<checkpoint>.jsonl`), so an interrupted scan
resumes at the next checkpoint; `summarize_lens` reads them back.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch

from interp.attribution import ABSTAIN, Decision, attribute
from interp.checkpoints import get_checkpoint, load_adapter
from interp.lens import OPS, DecisionLens, LensItem
from interp.models import apply_checkpoint, load_base_model, load_tokenizer, resolve_device
from interp.patching import build_patch_sets, run_weight_patching

logger = logging.getLogger(__name__)


def _gpu_gb() -> float:
    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 1e9
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


def _free(model) -> None:
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_lens(
    names: list[str], items: list[LensItem], adapters_root: Path, snapshot: Path, out: Path
) -> dict[str, float]:
    """Lens readouts for each checkpoint; returns seconds per checkpoint actually run."""
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(snapshot)
    device = resolve_device()
    timings = {}
    for name in names:
        path = out / f"{name}.jsonl"
        if path.exists():
            logger.info("lens %s: already done, skipped", name)
            continue
        start = time.monotonic()
        model = load_base_model(snapshot, device)
        apply_checkpoint(model, get_checkpoint(name), adapters_root)
        lens = DecisionLens(model, tokenizer)
        rows = []
        for i, item in enumerate(items):
            rows.append(json.dumps(asdict(lens.readout(item))))
            if (i + 1) % 50 == 0:
                logger.info("lens %s: %d/%d items", name, i + 1, len(items))
        path.with_suffix(".partial").write_text("\n".join(rows) + "\n")
        path.with_suffix(".partial").rename(path)
        timings[name] = round(time.monotonic() - start, 1)
        logger.info("lens %s: %d items in %.0f s", name, len(items), timings[name])
        _free(model)
    return timings


def _share(probs: dict[str, float], op: str) -> float:
    return probs[op] / sum(probs.values())


def _lead_layer(op_probs: list[dict[str, float]], op: str) -> int | None:
    """First layer (1-based) from which `op` stays the top op token through the last layer."""
    lead = None
    for layer, probs in enumerate(op_probs, start=1):
        lead = (lead or layer) if max(probs, key=probs.get) == op else None
    return lead


def summarize_lens(out: Path, names: list[str]) -> list[dict]:
    """Per checkpoint x kind: final-layer op shares, P(act), and where `forget` takes the lead."""
    rows = []
    for name in names:
        readouts = [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]
        for kind in sorted({r["kind"] for r in readouts}):
            mine = [r for r in readouts if r["kind"] == kind]
            leads = [_lead_layer(r["op_probs"], "forget") for r in mine]
            acts = [r["act_probs"][-1] for r in mine if r["act_probs"]]
            rows.append(
                {
                    "checkpoint": name,
                    "kind": kind,
                    "items": len(mine),
                    **{
                        f"share_{op}": mean(_share(r["op_probs"][-1], op) for r in mine)
                        for op in OPS
                    },
                    "p_act": mean(acts) if acts else None,
                    "forget_leads_frac": sum(x is not None for x in leads) / len(mine),
                    "forget_lead_layer_mean": (
                        mean(x for x in leads if x is not None) if any(leads) else None
                    ),
                }
            )
    return rows


def forget_share_by_layer(out: Path, name: str, kind: str) -> list[float]:
    readouts = [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]
    mine = [r["op_probs"] for r in readouts if r["kind"] == kind]
    layers = len(mine[0])
    return [mean(_share(op_probs[layer], "forget") for op_probs in mine) for layer in range(layers)]


def run_patching(
    base_name: str,
    donor_name: str,
    items: list[LensItem],
    adapters_root: Path,
    snapshot: Path,
    width: int,
) -> list[dict]:
    """Donor's last adapter patched into `base_name` band by band, then by module on all layers."""
    model = load_base_model(snapshot, resolve_device())
    apply_checkpoint(model, get_checkpoint(base_name), adapters_root)
    lens = DecisionLens(model, load_tokenizer(snapshot))
    delta = load_adapter(adapters_root, get_checkpoint(donor_name).adapters[-1])
    layers = len(model.model.layers)
    results = run_weight_patching(model, lens, delta, build_patch_sets(layers, width), items)
    for module in sorted({m for _, m in delta}):
        everything = [(f"all, {module} only", tuple(range(layers)))]
        results += run_weight_patching(model, lens, delta, everything, items, modules=(module,))
    _free(model)
    return [asdict(r) for r in results]


def run_attribution(
    names: list[str], decisions: list[Decision], adapters_root: Path, snapshot: Path, out: Path
) -> None:
    """Attributions for each checkpoint, one JSONL per checkpoint (`<name>.jsonl`, resumable):
    per decision, each target's log-prob and per-span scores and token counts. The token-level
    result of the first decision of each target kind is kept as `example-<name>-<target>.json`."""
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(snapshot)
    for name in names:
        path = out / f"{name}.jsonl"
        if path.exists():
            logger.info("attribution %s: already done, skipped", name)
            continue
        model = load_base_model(snapshot, resolve_device())
        apply_checkpoint(model, get_checkpoint(name), adapters_root)
        lens = DecisionLens(model, tokenizer)
        rows, examples = [], set()
        for i, decision in enumerate(decisions):
            start = time.monotonic()
            results = attribute(lens, decision)
            rows.append(
                {
                    "checkpoint": name,
                    "item": decision.id,
                    "target": decision.target,
                    "category": decision.category,
                    "nuance": decision.nuance,
                    "candidates": list(decision.candidates),
                    "gold": decision.gold,
                    "found": decision.is_found() if decision.target == "answer" else None,
                    "seconds": time.monotonic() - start,
                    "results": {
                        r.target: {
                            "logprob": r.logprob,
                            "by_span": r.by_span,
                            "tokens": {s: r.spans.count(s) for s in r.by_span},
                        }
                        for r in results
                    },
                }
            )
            if decision.target not in examples:
                examples.add(decision.target)
                (out / f"example-{name}-{decision.target}.json").write_text(
                    json.dumps([asdict(r) for r in results])
                )
            if (i + 1) % 20 == 0:
                logger.info(
                    "attribution %s: %d/%d decisions, %.1f GB on the GPU",
                    name,
                    i + 1,
                    len(decisions),
                    _gpu_gb(),
                )
        partial = path.with_suffix(".partial")
        partial.write_text("".join(json.dumps(r) + "\n" for r in rows))
        partial.rename(path)
        logger.info("attribution %s: %d decisions", name, len(decisions))
        _free(model)


def _softmax(logprobs: list[float]) -> list[float]:
    top = max(logprobs)
    exp = [math.exp(x - top) for x in logprobs]
    return [e / sum(exp) for e in exp]


def summarize_answers(rows: list[dict]) -> list[dict]:
    """Answer decisions: the candidate distribution (renormalized over the candidates) by
    checkpoint x category x whether the search had found the gold value."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["target"] == "answer":
            groups[(r["checkpoint"], r["category"], r["found"])].append(r)
    out = []
    for (name, category, found), mine in groups.items():
        p_gold, p_abstain, p_stale = [], [], []
        for r in mine:
            probs = _softmax(
                [r["results"][f"answer:{i}"]["logprob"] for i in range(len(r["candidates"]))]
            )
            abstain = sum(p for c, p in zip(r["candidates"], probs, strict=True) if ABSTAIN in c)
            p_gold.append(probs[r["gold"]])
            p_abstain.append(abstain)
            p_stale.append(1.0 - probs[r["gold"]] - abstain)
        out.append(
            {
                "checkpoint": name,
                "category": category,
                "found": found,
                "items": len(mine),
                "p_gold": mean(p_gold),
                "p_abstain": mean(p_abstain),
                "p_stale": mean(p_stale),
            }
        )
    return out


def _contrasts(r: dict) -> dict[str, dict]:
    """Per decision, the attributions to summarize: the target itself, or gold minus a foil."""
    res = r["results"]
    if r["target"] != "answer":
        return {r["target"]: res[r["target"]]}
    gold = res[f"answer:{r['gold']}"]
    out = {}
    for i, c in enumerate(r["candidates"]):
        if i == r["gold"]:
            continue
        foil = res[f"answer:{i}"]
        name = "answer vs abstain" if ABSTAIN in c else "answer vs stale value"
        spans = set(gold["by_span"]) | set(foil["by_span"])
        out[name] = {
            "by_span": {
                s: gold["by_span"].get(s, 0.0) - foil["by_span"].get(s, 0.0) for s in spans
            },
            "tokens": {s: max(gold["tokens"].get(s, 0), foil["tokens"].get(s, 0)) for s in spans},
        }
    return out


def summarize_spans(rows: list[dict]) -> list[dict]:
    """Per checkpoint x contrast x category x span: mean summed score, mean per token, and the
    span's mean share of the decision's total |score|."""
    groups: dict[tuple, list[tuple[float, int, float]]] = defaultdict(list)
    for r in rows:
        for contrast, result in _contrasts(r).items():
            total = sum(abs(v) for v in result["by_span"].values()) or 1.0
            for span, score in result["by_span"].items():
                key = (r["checkpoint"], contrast, r["category"], span)
                groups[key].append((score, result["tokens"][span], abs(score) / total))
    return [
        {
            "checkpoint": k[0],
            "contrast": k[1],
            "category": k[2],
            "span": k[3],
            "items": len(v),
            "mean_score": mean(x[0] for x in v),
            "mean_score_per_token": mean(x[0] / x[1] for x in v if x[1]),
            "abs_share": mean(x[2] for x in v),
        }
        for k, v in sorted(groups.items())
    ]
