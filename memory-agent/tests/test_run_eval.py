"""run_eval.sh (the submission's eval_command) and the eval.py pieces it relies on, on CPU.

The heuristic agent stands in for a model and a fake post stands in for the judge: nothing is
served, called or billed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import budget
import eval as eval_mod
from memory_agent import result_block
from memory_agent.schema import dump_episodes, load_episodes

HERE = Path(__file__).resolve().parents[1]
SCRIPT = HERE / "run_eval.sh"
DATA = HERE / "fixtures" / "episodes.jsonl"


def wrapper(tmp_path: Path, *args: str, key: str = "") -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "OPENROUTER_API_KEY": key,
        "TMPDIR": str(tmp_path),
        "HALO_BUDGET_LEDGER": str(tmp_path / "no-ledger.jsonl"),
    }
    return subprocess.run(
        ["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=300
    )


def test_heuristic_run_prints_one_block_and_writes_json_outside_the_repo(tmp_path):
    out = tmp_path / "res"
    proc = wrapper(tmp_path, "--model", "heuristic", "--seed", "0", "--data", str(DATA),
                   "--out", str(out))  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert "JUDGE OFF" in proc.stderr  # auto without a key says so loudly
    assert proc.stdout.count("MemScore result") == 1
    result = json.loads((out / "result.json").read_text())
    assert result["judge_mode"] == "off" and result["memscore_judged"] is None
    assert result["lookup"] == "v2" and result["prompt"] == "v2"
    summary = json.loads((out / "summary.json").read_text())
    assert result["memscore_code"] == round(100 * summary["memscore"], 1)
    assert set(result["categories"]) == {"recall", "update", "forget", "proactive", "abstain"}


def test_dry_run_starts_nothing_and_uses_the_halo_vllm_image(tmp_path):
    out = tmp_path / "dry"
    proc = wrapper(tmp_path, "--model", "org/model", "--seed", "2", "--data", str(DATA),
                   "--out", str(out), "--vllm", "docker", "--dry-run")  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert "public.ecr.aws/whitecircle/halo:vllm-0.32.0" in proc.stdout
    assert "--tool-call-parser hermes" in proc.stdout
    assert "--lookup v2 --prompt v2" in proc.stdout and "--seed 2" in proc.stdout
    assert not (out / "summary.json").exists()


def test_judge_on_without_a_key_refuses(tmp_path):
    proc = wrapper(tmp_path, "--model", "heuristic", "--seed", "0", "--data", str(DATA),
                   "--judge", "on", "--dry-run")  # fmt: skip
    assert proc.returncode == 2 and "OPENROUTER_API_KEY" in proc.stderr


def test_judged_dry_run_skips_the_absent_ledger(tmp_path):
    proc = wrapper(tmp_path, "--model", "heuristic", "--seed", "0", "--data", str(DATA),
                   "--dry-run", key="sk-test")  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert "--judge openrouter --no-ledger" in proc.stdout and "no spend ledger" in proc.stderr


def test_results_inside_the_repo_are_refused(tmp_path):
    proc = wrapper(tmp_path, "--model", "heuristic", "--seed", "0", "--data", str(DATA),
                   "--out", str(HERE / "tmp-results"), "--dry-run")  # fmt: skip
    assert proc.returncode == 2 and "inside the repo" in proc.stderr


def test_no_ledger_judge_counts_tokens_and_writes_no_ledger(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(budget, "LEDGER", ledger)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    calls = []

    def fake_post(base_url, key):
        def post(path, body):
            calls.append(body)
            return {
                "answers": {"match": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 100, "output_tokens": 2, "cost": 0.001},
            }

        return post

    judge_only = {"judge_only": True, "reference_answer": "the answer", "must_include": []}
    episodes = [  # every probe judge-only, so each one goes to the (fake) judge
        e.model_copy(
            update={
                "probes": [
                    p.model_copy(update={"check": p.check.model_copy(update=judge_only)})
                    for p in e.probes
                ]
            }
        )
        for e in load_episodes(DATA)
    ]
    data = tmp_path / "judged.jsonl"
    dump_episodes(episodes, data)
    monkeypatch.setattr(eval_mod, "judge_http_post", fake_post)
    # The heuristic never writes a FINAL line, so judge every reply by giving it one.
    monkeypatch.setattr(eval_mod, "prejudge", lambda probe, reply: ("", "FINAL: something"))
    summary = eval_mod.main(["--model", "heuristic", "--data", str(data), "--judge",
                             "openrouter", "--no-ledger"])  # fmt: skip
    usage = summary["judge"]["usage"]
    assert calls and usage["calls"] == len(calls)
    assert usage["input_tokens"] == 100 * len(calls) and usage["output_tokens"] == 2 * len(calls)
    assert abs(usage["cost"] - 0.001 * len(calls)) < 1e-9
    assert not ledger.exists()
    result = result_block.build_result(summary, "heuristic", 0, 1.0, "judged")
    assert result["memscore_judged"] == round(100 * summary["memscore"], 1)
    assert result["memscore_code"] == round(100 * summary["memscore_code"], 1)
    assert result["judge"]["calls"] == len(calls)


def test_scratch_packages_are_pinned_and_reach_eval_only_not_vllm(tmp_path):
    """A missing lookup dependency is installed pinned to the image's versions, and the scratch
    folder stays off vLLM's PYTHONPATH (unpinned, it once shadowed the image's numpy there)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pip_args = tmp_path / "pip-args.txt"
    vllm_path = tmp_path / "vllm-pythonpath.txt"
    shim = bin_dir / "py"
    shim.write_text(f"""#!/bin/bash
case "$*" in
  *"import model2vec"*) exit 1 ;;
  "-m pip freeze") printf 'numpy==1.26.4\\nfoo @ file:///wheel\\n'; exit 0 ;;
  "-m pip install"*) echo "$*" > {pip_args}; exit 0 ;;
esac
exec {sys.executable} "$@"
""")
    fake_vllm = bin_dir / "vllm"
    fake_vllm.write_text(f'#!/bin/bash\necho "${{PYTHONPATH:-}}" > {vllm_path}\nexit 1\n')
    shim.chmod(0o755)
    fake_vllm.chmod(0o755)
    env = {**os.environ, "PYTHON": str(shim), "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "OPENROUTER_API_KEY": "", "TMPDIR": str(tmp_path), "VLLM_PORT": "18999"}  # fmt: skip
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        ["bash", str(SCRIPT), "--model", "org/m", "--seed", "0", "--data", str(DATA),
         "--vllm", "local", "--out", str(tmp_path / "res")],  # fmt: skip
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 1 and "vLLM exited during startup" in proc.stderr, proc.stderr
    args = pip_args.read_text().split()
    constraints = Path(args[args.index("-c") + 1])
    assert constraints.read_text() == "numpy==1.26.4\n"  # pinned; a URL line would break pip -c
    assert "pylib" not in vllm_path.read_text()


SUITE = ("longmemeval_s100", "longmemeval_s100_forget", "locomo10", "locomo10_forget")


def test_external_dry_run_fetches_the_suite_and_runs_each_file_apart(tmp_path):
    out = tmp_path / "ext"
    proc = wrapper(tmp_path, "--model", "org/model", "--seed", "0", "--suite", "external",
                   "--out", str(out), "--vllm", "docker", "--dry-run")  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    base = "https://huggingface.co/datasets/Sajjadur/memento-external-evals/resolve/main/"
    for name in (*(f"{s}.jsonl" for s in SUITE), "excluded_probes.json"):
        assert base + name in proc.stdout
    for s in SUITE:
        assert f"--out {out}/{s} " in proc.stdout
    assert proc.stdout.count("--lookup v2 --prompt v2") == 4
    assert not any(out.rglob("*.jsonl"))  # nothing downloaded or scored


def test_external_suite_refuses_data_and_memops_refuses_data_dir(tmp_path):
    proc = wrapper(tmp_path, "--model", "heuristic", "--seed", "0", "--suite", "external",
                   "--data", str(DATA), "--dry-run")  # fmt: skip
    assert proc.returncode == 2 and "--data-dir" in proc.stderr
    proc = wrapper(tmp_path, "--model", "heuristic", "--seed", "0", "--data-dir", str(tmp_path),
                   "--dry-run")  # fmt: skip
    assert proc.returncode == 2 and "--suite external" in proc.stderr


def test_external_heuristic_run_scores_every_file_and_applies_the_exclusions(tmp_path):
    data_dir = tmp_path / "ext-data"
    data_dir.mkdir()
    episodes = load_episodes(DATA)
    for s in SUITE:
        dump_episodes(episodes, data_dir / f"{s}.jsonl")
    dropped = episodes[0].probes[0].id
    (data_dir / "excluded_probes.json").write_text(json.dumps({"locomo10_forget.jsonl": [dropped]}))
    out = tmp_path / "res"
    proc = wrapper(tmp_path, "--model", "heuristic", "--seed", "0", "--suite", "external",
                   "--data-dir", str(data_dir), "--out", str(out), "--judge", "off")  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("External suite") == 1 and "MemScore result" not in proc.stdout
    result = json.loads((out / "result.json").read_text())
    assert set(result["files"]) == set(SUITE) and result["excluded_probes"] == 1
    hits = sum(p.id == dropped for e in episodes for p in e.probes)  # fixture ids repeat
    for s in SUITE:
        scored = json.loads((out / s / "summary.json").read_text())["probes"]
        acc = result["files"][s]["accuracy"]
        assert sum(v["n"] for k, v in acc.items() if not k.endswith("overall")) == scored - hits
