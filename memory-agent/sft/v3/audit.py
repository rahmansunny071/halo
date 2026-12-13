"""Data-quality audit of the SFT v3 build: `python -m sft.v3.audit --sft train-v3.jsonl ...`.

CPU only, no model calls. Complements `guardrails.data_quality` (schema, tool-call JSON, endings,
secrets, leaks into the eval splits, PII, near duplicates), which is run on the same file. This adds
what is specific to v3:

1. Provenance: every memory row is traced back to the teacher run it came from (by the hash of its
   conversation), giving its teacher, stage, and the scorer's verdict on its probe.
2. Labels: probe rows were passed by the code scorer (update = newest value, forget = the value is
   gone, abstain = an abstention); rows whose probe is judge-only were never scored by code and are
   counted apart. Abstain rows are checked to have no `must_include` of the probe in any search result.
   #75: no answerable probe row abstains when a search result held its answer.
3. Leakage: no teacher hint text anywhere in a row; every system prompt is prompt v2 (the found-note
   rules); no probe's gold appears in the system prompt; memory_search results are lookup v2's.
4. Format by teacher: FINAL line, tool-call JSON, reasoning fields or think tags left in content.
5. Distribution: category x teacher x whole/partial episode; exact duplicate rate.
6. A readable sample of rows for a person to read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[2]
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from memory_agent import overabstain  # noqa: E402
from memory_agent.agents import TEACHER_HINTS  # noqa: E402
from memory_agent.episode import FOUND_NOTE_RULES  # noqa: E402
from memory_agent.schema import load_episodes  # noqa: E402
from memory_agent.scoring import parse_final  # noqa: E402
from memory_agent.text import contains  # noqa: E402
from sft.v3.teacher_rollout import read_jsonl  # noqa: E402

THINK = re.compile(r"<think>|</think>|<\|channel\|>|<\|start\|>|analysis<\|message\|>", re.I)


def convo_hash(messages: list[dict]) -> str:
    return hashlib.blake2b(json.dumps(messages, sort_keys=True).encode(), digest_size=12).hexdigest()


def index_runs(folders: list[Path]) -> dict[str, dict]:
    """conversation hash -> {agent, stage, result (or None for a session)}."""
    out: dict[str, dict] = {}
    for folder in folders:
        path = folder / "episodes.jsonl"
        if not path.exists():
            path = folder / "partial.jsonl"
        judged = {}
        if (folder / "judged.jsonl").exists():
            judged = {r["episode_id"]: {x["probe_id"]: x for x in r["results"]}
                      for r in read_jsonl(folder / "judged.jsonl")}  # fmt: skip
        for run in read_jsonl(path):
            jr = judged.get(run["episode_id"], {})
            results = [jr.get(r["probe_id"], r) if r["passed"] is None else r
                       for r in run.get("results", [])]  # fmt: skip
            first = len(run["conversations"]) - len(results)
            for i, convo in enumerate(run["conversations"]):
                res = results[i - first] if i >= first else None
                out.setdefault(convo_hash(convo), {
                    "agent": run["agent"], "stage": folder.name, "result": res,
                    "objective": run["reward"]["objective"],
                })  # fmt: skip
    return out


def hint_snippets() -> list[str]:
    snips = []
    for text in TEACHER_HINTS.values():
        for part in re.split(r"(?<=[.!?])\s+", text):
            if len(part) > 40:
                snips.append(part[:60])
    return snips


def audit(rows: list[dict], runs: dict[str, dict], episodes: dict, sample_n: int, seed: int,
          index=None):  # noqa: ANN001  # noqa: PLR0912, PLR0915, C901
    rep: dict = {"rows": len(rows)}
    hints = hint_snippets()
    rules = FOUND_NOTE_RULES.strip().splitlines()[1].strip()  # a line only prompt v2 has
    mem = [r for r in rows if r["category"] != "general"]
    gen = [r for r in rows if r["category"] == "general"]
    rep["memory_rows"], rep["general_rows"] = len(mem), len(gen)

    issues: dict[str, list[str]] = defaultdict(list)
    dist = Counter()
    fmt: dict[str, Counter] = defaultdict(Counter)
    labels = Counter()
    for r in mem:
        base_id = r["id"].removesuffix(":x2")
        info = runs.get(convo_hash(r["messages"]))
        if info is None:
            issues["not traced to a teacher run"].append(base_id)
            continue
        teacher = "mistral" if "mistral" in info["agent"] else "gpt-oss"
        whole = info["objective"] >= 1.0  # a 1.0 run is kept whole; probe-only rows come from below
        kind = r["category"] or "session"
        dist[(kind, teacher, "whole episode" if whole else "probe only")] += 1
        if r["generated_with"] != [info["agent"]]:
            issues["generated_with differs from the run's agent"].append(base_id)
        msgs = r["messages"]
        sys_text = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
        if rules not in sys_text:
            issues["system prompt is not prompt v2"].append(base_id)
        blob = json.dumps(msgs, ensure_ascii=False)
        if any(h in blob for h in hints):
            issues["teacher hint text in the row"].append(base_id)
        # format
        f = fmt[teacher]
        f["rows"] += 1
        for m in msgs:
            if m["role"] != "assistant":
                continue
            f["assistant turns"] += 1
            if any(k in m for k in ("reasoning", "reasoning_content", "thinking")):
                f["reasoning field kept"] += 1
            if THINK.search(m.get("content") or ""):
                f["think/channel tags in content"] += 1
            for c in m.get("tool_calls") or []:
                f["tool calls"] += 1
                try:
                    json.loads(c["function"]["arguments"])
                except (ValueError, KeyError, TypeError):
                    f["tool-call arguments not JSON"] += 1
        searches = overabstain.search_results(msgs)
        f["search results"] += len(searches)
        f["search results with now:/before:"] += sum("now:" in s for s in searches)
        if r["probe_id"] is None:
            continue
        # probe rows: labels
        ep = episodes.get(r["episode_id"])
        probe = next((p for p in ep.probes if p.id == r["probe_id"]), None) if ep else None
        res = info["result"] or {}
        final = parse_final(overabstain.final_reply(msgs))
        if probe is None:
            issues["probe not in its episode"].append(base_id)
            continue
        golds = [v for g in probe.check.must_include for v in g]
        # the profile after "Pinned profile:" is the agent's own memory; the found-note examples and
        # "Today is <date>" are the same for every row (a date or "Dec 5" there is not a leak)
        fixed = sys_text.split("Pinned profile:")[0].replace(FOUND_NOTE_RULES, "")
        fixed = re.sub(r"Today is [^\n]*", "", fixed)
        if any(len(v) > 3 and contains(fixed, v) for v in golds):
            issues["a gold value is in the system prompt"].append(base_id)
        if probe.check.judge_only:
            ok = res.get("passed") is True
            labels[(kind, "judge-only: judge passed" if ok else "judge-only: NOT judge-passed")] += 1
            if not ok:
                issues["judge-only row the judge did not pass"].append(base_id)
            if not final.text and not final.abstained:
                issues["judge-only row with no FINAL answer"].append(base_id)
            continue
        labels[(kind, "code-scored passed" if res.get("passed") is True else "NOT passed")] += 1
        if res.get("passed") is not True:
            issues["probe row the scorer did not pass"].append(base_id)
        if probe.check.abstain:
            if not final.abstained:
                issues["abstain probe row does not abstain"].append(base_id)
        elif overabstain.answerable(probe.check):
            hit, abst = overabstain.found_and_abstained(probe.check, msgs)
            if abst:
                issues["#75: abstains although the search found the answer"].append(base_id)
            labels[(kind, "answer found by a search" if hit else "answer not in any search")] += 1
    rep["issues"] = {k: {"count": len(v), "examples": v[:5]} for k, v in issues.items()}
    rep["distribution"] = [{"category": c, "teacher": t, "source": s, "rows": n}
                           for (c, t, s), n in sorted(dist.items())]  # fmt: skip
    rep["labels"] = [{"category": c, "check": k, "rows": n} for (c, k), n in sorted(labels.items())]
    rep["format_by_teacher"] = {t: dict(c) for t, c in fmt.items()}
    hashes = Counter(convo_hash(r["messages"]) for r in rows)
    boosted = sum(r["id"].endswith(":x2") for r in rows)
    rep["duplicates"] = {
        "rows in a repeated conversation (beyond the first)": sum(n - 1 for n in hashes.values()),
        "of which the planned x2 copies": boosted,
        "ids repeated": sum(n - 1 for n in Counter(r["id"] for r in rows).values() if n > 1),
    }
    if index is not None:
        hits = [r["id"] for r in rows if any(
            m["role"] in ("user", "assistant") and index.hit(m.get("content") or "")
            for m in r["messages"] if r["category"] != "general")]  # fmt: skip
        rep["contamination_memory_rows"] = {"rows hitting the eval index": len(hits),
                                            "examples": hits[:5], "sources": index.sources}  # fmt: skip
        if hits:
            issues["memory row overlaps an eval set (exact or 13-gram)"] = hits
            rep["issues"] = {k: {"count": len(v), "examples": v[:5]} for k, v in issues.items()}
    rep["general"] = {
        "by_source": dict(Counter(r["id"].rsplit("-", 1)[0] for r in gen)),
        "with tools": sum(bool(r["tools"]) for r in gen),
        "think tags": sum(bool(THINK.search(r["messages"][-1]["content"])) for r in gen),
    }
    rng = random.Random(seed)
    picks = rng.sample(mem, min(sample_n - 4, len(mem))) + rng.sample(gen, min(4, len(gen)))
    return rep, picks


def render_sample(rows: list[dict], runs: dict[str, dict]) -> str:
    out = ["# SFT v3: random rows for reading\n"]
    for r in rows:
        info = runs.get(convo_hash(r["messages"])) or {}
        out.append(f"\n## {r['id']} · {r['category'] or 'session'} · {r['generated_with'][0]}"
                   f" · stage {info.get('stage', '-')}\n")  # fmt: skip
        for m in r["messages"]:
            if m["role"] == "system":
                out.append(f"**system** ({len(m['content'])} chars, prompt v2; not shown)\n")
                continue
            text = (m.get("content") or "").strip()
            calls = [f"`{c['function']['name']}({c['function']['arguments']})`"
                     for c in m.get("tool_calls") or []]  # fmt: skip
            body = (text[:700] + (" …" if len(text) > 700 else "")) if text else ""
            out.append(f"**{m['role']}**: {body} {' '.join(calls)}".rstrip() + "\n")
    return "\n".join(out)


def render(rep: dict) -> str:
    lines = ["# SFT v3 data audit\n", f"Rows {rep['rows']}: memory {rep['memory_rows']}, "
             f"general {rep['general_rows']}.\n", "## Issues\n"]  # fmt: skip
    if not rep["issues"]:
        lines.append("None.\n")
    for k, v in rep["issues"].items():
        lines.append(f"- {k}: {v['count']} (e.g. {', '.join(v['examples'])})")
    lines.append("\n## Distribution (memory rows)\n\n| category | teacher | source | rows |\n|---|---|---|---|")
    lines += [f"| {d['category']} | {d['teacher']} | {d['source']} | {d['rows']} |" for d in rep["distribution"]]
    lines.append("\n## Probe labels\n\n| category | check | rows |\n|---|---|---|")
    lines += [f"| {d['category']} | {d['check']} | {d['rows']} |" for d in rep["labels"]]
    lines.append("\n## Format by teacher\n")
    for t, c in rep["format_by_teacher"].items():
        lines.append(f"- {t}: " + ", ".join(f"{k} {v}" for k, v in c.items()))
    lines.append("\n## Duplicates\n")
    lines += [f"- {k}: {v}" for k, v in rep["duplicates"].items()]
    if "contamination_memory_rows" in rep:
        c = rep["contamination_memory_rows"]
        lines.append(f"\n## Memory rows vs the eval-set index\n\n- rows hitting it: "
                     f"{c['rows hitting the eval index']} (sources: {c['sources']})")
    lines.append("\n## General rows\n")
    lines += [f"- {k}: {v}" for k, v in rep["general"].items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sft", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--regress-data", type=Path, default=None, help="guardrails.regress --data")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "halo-l15")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True, help="folder for report.md/json, sample.md")
    args = ap.parse_args(argv)
    rows = read_jsonl(args.sft)
    runs = index_runs(args.runs)
    episodes = {e.id: e for e in load_episodes(args.train)}
    index = None
    if args.regress_data:
        # Memory rows vs the external sets only (IFEval, GSM8K test, L14 MMLU/BFCL). MemScore's own
        # splits share ConvoMem filler with train by design; their leak check is guardrails.
        # data_quality section 6 (overlap share per row and exact long turns), run beside this.
        from sft.v3 import contamination as cm  # noqa: PLC0415

        index = cm.Index()
        for name, texts in cm.hub_texts(args.cache).items():
            index.add(name, texts)
        for skill in ("mmlu", "bfcl"):
            index.add(f"l14-{skill}", cm.regress_texts(skill, args.regress_data))
    rep, picks = audit(rows, runs, episodes, args.sample, args.seed, index)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(rep, indent=1))
    (args.out / "report.md").write_text(render(rep))
    (args.out / "sample.md").write_text(render_sample(picks, runs))
    print(render(rep))
    return 1 if rep["issues"] else 0


if __name__ == "__main__":
    sys.exit(main())
