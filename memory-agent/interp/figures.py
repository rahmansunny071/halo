"""Static figures for the writeup, drawn with matplotlib from the tables the reports write."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from interp.checkpoints import MODULES  # noqa: E402
from interp.scores import CheckpointScores  # noqa: E402

SERIES = ("#257de0", "#f47230", "#00b894", "#d28e05", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "seq-blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2370cd", "#efefef", "#e76624"])

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


_TEXT_FIELDS = ("checkpoint", "module", "pair")


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return [
            {k: v if k in _TEXT_FIELDS else (float(v) if v else None) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def _grid(rows: list[dict], name: str, field: str, modules: tuple[str, ...]) -> list[list[float]]:
    cell = {(int(r["layer"]), r["module"]): r[field] for r in rows if r["checkpoint"] == name}
    layers = max(k[0] for k in cell) + 1
    return [[cell.get((layer, m), float("nan")) for m in modules] for layer in range(layers)]


def _heatmap(ax, grid, modules, title, cmap=BLUES, vmin=None, vmax=None, label="") -> None:
    image = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(range(len(modules)), [m.replace("_proj", "") for m in modules])
    ax.set_yticks(range(0, len(grid), 5))
    ax.set_ylabel("layer")
    ax.set_title(title)
    bar = plt.colorbar(image, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label(label, color=INK_2)
    bar.outline.set_visible(False)


def plot_weight_heatmaps(norms: list[dict], out: Path) -> None:
    """SFT v1, SFT v2 (all modules) and GRPO 300 (q, v) relative delta norms, layer x module."""
    fig, axes = plt.subplots(
        1, 3, figsize=(12, 5.2), gridspec_kw={"width_ratios": [7, 7, 2.6], "wspace": 0.45}
    )
    sft = [_grid(norms, n, "relative", MODULES) for n in ("sft-v1", "sft-v2")]
    top = max(v for g in sft for row in g for v in row) * 100
    for ax, name, grid in zip(axes[:2], ("SFT v1", "SFT v2"), sft, strict=True):
        pct = [[v * 100 for v in row] for row in grid]
        _heatmap(ax, pct, MODULES, f"{name}: ||ΔW|| / ||W||", vmin=0, vmax=top, label="%")
    rl = [
        [v * 100 for v in row]
        for row in _grid(norms, "grpo-b-300", "relative", ("q_proj", "v_proj"))
    ]
    low = min(min(row) for row in rl)
    _heatmap(axes[2], rl, ("q_proj", "v_proj"), "GRPO 300 (on SFT v2)", vmin=low, label="%")
    fig.suptitle(
        "Where training moved the weights (relative LoRA delta norm per layer and module)",
        color=INK,
        x=0.02,
        ha="left",
    )
    fig.savefig(out)
    plt.close(fig)


def plot_rl_trajectory(norms: list[dict], scores: list[CheckpointScores], out: Path) -> None:
    """Two panels on a shared step axis: total RL delta norm, and judged test MemScore."""
    totals: dict[str, float] = defaultdict(float)
    steps: dict[str, tuple[str, int]] = {}
    for r in norms:
        name = r["checkpoint"]
        if not name.startswith("grpo-"):
            continue
        totals[name] += r["norm"] ** 2
        _, branch, step = name.split("-")
        steps[name] = (branch, int(step))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True)
    for color, branch in zip(SERIES[:2], ("b", "a"), strict=True):
        pts = sorted((s, totals[n] ** 0.5) for n, (b, s) in steps.items() if b in (branch, "main"))
        top.plot(
            *zip(*pts, strict=True),
            color=color,
            lw=2,
            marker="o",
            ms=4,
            label=f"branch {branch.upper()}",
        )
        sc = sorted(
            (s.step, s.judged_memscore)
            for s in scores
            if s.branch in (branch, "main") and s.judged_memscore is not None
        )
        bottom.plot(*zip(*sc, strict=True), color=color, lw=2, marker="o", ms=4)
    sft = next(s for s in scores if s.checkpoint == "sft-v2")
    bottom.plot([0], [sft.judged_memscore], marker="s", color=INK_2, ms=6)
    bottom.annotate(
        "SFT v2", (0, sft.judged_memscore), xytext=(6, -3), textcoords="offset points", color=INK_2
    )
    top.set_ylabel("||Δ RL|| (all q, v)")
    top.set_title("GRPO's weight change keeps growing while the score flattens")
    top.legend(loc="lower right")
    bottom.set_ylabel("judged test MemScore")
    bottom.set_xlabel("GRPO step (A and B fork from main at 150)")
    for ax in (top, bottom):
        ax.grid(axis="y")
    fig.savefig(out)
    plt.close(fig)


def plot_rl_sft_overlap(pairs: list[dict], out: Path) -> None:
    """Per layer, how much of RL's top-8 directions lie in SFT v2's, against a random baseline."""
    rows = [p for p in pairs if p["pair"] == "sft-v2 vs grpo-b-300"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, module in zip(axes, ("q_proj", "v_proj"), strict=True):
        mine = sorted((int(p["layer"]), p) for p in rows if p["module"] == module)
        layers = [layer for layer, _ in mine]
        for color, side, name in (
            (SERIES[0], "out", "output space"),
            (SERIES[1], "in", "input space"),
        ):
            ax.plot(layers, [p[f"overlap_{side}"] for _, p in mine], color=color, lw=2, label=name)
            ax.plot(layers, [p[f"random_{side}"] for _, p in mine], color=color, lw=1, ls=":")
        ax.set_title(f"{module}: overlap of RL and SFT top-8 subspaces")
        ax.set_xlabel("layer")
        ax.grid(axis="y")
    axes[0].set_ylabel("mean cos² of principal angles")
    axes[0].legend(title="dotted: random baseline (k/d)", loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def plot_leak_causes(rows: list[dict], order: list[str], out: Path) -> None:
    """Stacked leak causes per checkpoint: N2 (asked to forget) and N11 (secret never to store)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"wspace": 0.25})
    by = {(r["checkpoint"], r["nuance"]): r for r in rows}
    names = [n for n in order if (n, "N2-forget-delete") in by]
    x = range(len(names))
    n2 = [by[(n, "N2-forget-delete")] for n in names]
    no_call = [r.get("cause: no forget call", 0) * 100 for r in n2]
    resaved = [r.get("cause: no forget call, re-saved the value", 0) * 100 for r in n2]
    elsewhere = [
        sum(v for k, v in r.items() if k.startswith("cause: forgot a key")) * 100 for r in n2
    ]
    left.bar(x, no_call, color=SERIES[1], width=0.7, label="no memory_forget call")
    bottom = no_call
    if any(resaved):
        left.bar(x, resaved, bottom=bottom, color=SERIES[3], width=0.7, label="no call, re-saved")
        bottom = [a + b for a, b in zip(bottom, resaved, strict=True)]
    left.bar(
        x,
        elsewhere,
        bottom=bottom,
        color=SERIES[0],
        width=0.7,
        edgecolor="white",
        linewidth=1,
        label="forgot a key, value kept in another note",
    )
    left.set_title("Asked to forget (N2): % of probes that leak, by cause")
    n11 = [by[(n, "N11-sensitive")]["leak_rate"] * 100 for n in names]
    right.bar(x, n11, color=SERIES[2], width=0.7)
    right.set_title("Secret said in passing (N11): % stored")
    for ax in (left, right):
        ax.set_xticks(list(x), [n.replace("grpo-", "") for n in names], rotation=45, ha="right")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    left.set_ylabel("% of probes")
    left.legend(loc="upper right")
    fig.savefig(out)
    plt.close(fig)


def plot_lens_forget(curves: dict[str, dict[str, list[float]]], out: Path) -> None:
    """Per kind, mean share of `forget` among the op tokens at every layer, one line per model."""
    kinds = list(curves)
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.2 * len(kinds), 3.6), sharey=True)
    for ax, kind in zip(axes, kinds, strict=True):
        for color, (name, values) in zip(SERIES, curves[kind].items(), strict=False):
            ax.plot(range(1, len(values) + 1), values, color=color, lw=2, label=name)
        ax.set_title(
            {
                "session_forget": "user asked to forget (gold: forget)",
                "session_noforget": "no forget request (forget is wrong)",
                "probe_search": "question turn (gold: search)",
            }.get(kind, kind)
        )
        ax.set_xlabel("layer (logit lens)")
        ax.grid(axis="y")
    axes[0].set_ylabel("P(forget) / P(any op)")
    axes[-1].legend(loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def plot_patching(rows: list[dict], title: str, out: Path) -> None:
    """Mean final P(forget share) with the donor's delta patched into each band of layers."""
    labels = list(dict.fromkeys(r["label"] for r in rows))
    values = [mean(r["op_share"]["forget"] for r in rows if r["label"] == lb) for lb in labels]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [SERIES[0] if lb.startswith("layers") else INK_2 for lb in labels]
    ax.bar(range(len(labels)), values, color=colors, width=0.7)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_ylabel("P(forget) / P(any op)")
    ax.set_title(title)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.savefig(out)
    plt.close(fig)


def plot_answer_outcomes(rows: list[dict], out: Path) -> None:
    """Teacher-forced choice among the FINAL lines after a search: gold, stale value or abstain,
    split by whether the search results held the gold value."""
    groups = [(c, f) for c in ("recall", "update") for f in (True, False)]
    names = list(dict.fromkeys(r["checkpoint"] for r in rows))
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups), 3.6), sharey=True)
    for ax, (category, found) in zip(axes, groups, strict=True):
        by = {r["checkpoint"]: r for r in rows if r["category"] == category and r["found"] == found}
        x = [n for n in names if n in by]
        bottom = [0.0] * len(x)
        for color, key, label in (
            (SERIES[0], "p_gold", "right answer"),
            (SERIES[1], "p_stale", "stale or wrong value"),
            (SERIES[3], "p_abstain", "abstain"),
        ):
            values = [by[n][key] for n in x]
            ax.bar(
                range(len(x)),
                values,
                bottom=bottom,
                color=color,
                width=0.7,
                edgecolor="white",
                linewidth=1,
                label=label,
            )
            bottom = [b + v for b, v in zip(bottom, values, strict=True)]
        items = by[x[0]]["items"] if x else 0
        hit = "answer in results" if found else "answer not in results"
        ax.set_title(f"{category}, {hit} (N={items})", fontsize=9)
        ax.set_xticks(range(len(x)), x, rotation=30, ha="right")
    axes[0].set_ylabel("mean probability")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_span_attribution(rows: list[dict], order: list[str], out: Path) -> None:
    """Share of |gradient x input| per context span, per decision type and checkpoint."""
    panels = list(dict.fromkeys((r["contrast"], r["category"]) for r in rows))
    names = [n for n in order if any(r["checkpoint"] == n for r in rows)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.6 * len(panels)), squeeze=False)
    for ax, (contrast, category) in zip(axes[:, 0], panels, strict=True):
        mine = [r for r in rows if r["contrast"] == contrast and r["category"] == category]
        spans = sorted(
            {r["span"] for r in mine},
            key=lambda s: -max(r["abs_share"] for r in mine if r["span"] == s),
        )[:8]
        width = 0.8 / len(names)
        for k, (color, name) in enumerate(zip(SERIES, names, strict=False)):
            by = {r["span"]: r for r in mine if r["checkpoint"] == name}
            xs = [i + (k - (len(names) - 1) / 2) * width for i in range(len(spans))]
            values = [by[s]["abs_share"] if s in by else 0.0 for s in spans]
            ax.bar(xs, values, width=width * 0.9, color=color, label=name)
        ax.set_xticks(range(len(spans)), [s.replace(" ", "\n", 1) for s in spans], fontsize=8)
        where = "" if category == "session" else f", {category}"
        ax.set_title(f"{contrast}{where}: share of |grad x input| by span", fontsize=9)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
