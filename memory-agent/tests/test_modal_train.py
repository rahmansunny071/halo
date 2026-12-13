"""modal/train.py builds the same functions on the Mac and inside the container, and fails fast.

Modal re-imports the module in each container and matches every function's dependencies (secrets,
image, volume) against what the launching machine sent. A dependency list that differs between the
two (Dec 4: secrets keyed on `sys.argv`) makes every container fail at startup, and Modal keeps
restarting it. These tests import the module under a fake `modal`, once as `modal run ...::grpo`
and once as the container entrypoint, and compare what each function was declared with.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

TRAIN = Path(__file__).resolve().parents[1] / "modal" / "train.py"


class _Chain:
    """Stands in for modal.Image: every builder method returns itself."""

    def __getattr__(self, name):
        return lambda *a, **k: self


def _fake_modal(declared: dict) -> types.ModuleType:
    m = types.ModuleType("modal")

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, **kwargs):
            def wrap(fn):
                declared[fn.__name__] = kwargs
                return fn

            return wrap

        def local_entrypoint(self):
            return lambda fn: fn

    m.App = App
    m.Image = types.SimpleNamespace(from_registry=lambda *a, **k: _Chain())
    m.Secret = types.SimpleNamespace(from_name=lambda name: ("secret", name))
    m.Volume = types.SimpleNamespace(from_name=lambda name, **k: ("volume", name))
    m.Dict = types.SimpleNamespace(from_name=lambda name, **k: {})
    return m


def _load(argv: list[str], monkeypatch) -> tuple[types.ModuleType, dict]:
    declared: dict = {}
    monkeypatch.setitem(sys.modules, "modal", _fake_modal(declared))
    monkeypatch.setattr(sys, "argv", argv)
    spec = importlib.util.spec_from_file_location("halo_modal_train", TRAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, declared


LOCAL = ["modal", "run", "modal/train.py::grpo", "--run", "x", "--config", "c", "--hours", "1"]
CONTAINER = ["/pkg/modal/_container_entrypoint.py"]


def _deps(declared: dict) -> dict:
    return {
        name: (kw.get("secrets"), kw.get("volumes"), kw.get("i6pn"), kw.get("gpu"))
        for name, kw in declared.items()
    }


@pytest.mark.parametrize("local", [LOCAL, ["modal", "run", "modal/train.py::sft"], ["modal"]])
def test_functions_declare_the_same_dependencies_locally_and_in_the_container(local, monkeypatch):
    _, here = _load(local, monkeypatch)
    _, there = _load(CONTAINER, monkeypatch)
    assert _deps(here) == _deps(there)


def test_the_grpo_job_gets_both_reward_keys(monkeypatch):
    _, declared = _load(CONTAINER, monkeypatch)
    secrets = {name for _, name in declared["grpo_job"]["secrets"]}
    assert {"openrouter-secret", "whitecircle-secret"} <= secrets


def test_module_level_code_never_reads_sys_argv():
    """Only function bodies may look at argv; module-level reads are how the Dec 4 bug happened."""
    tree = ast.parse(TRAIN.read_text())
    bodies = {
        id(n)
        for f in ast.walk(tree)
        if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef)
        for n in ast.walk(f)
    }
    reads = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and n.attr == "argv" and id(n) not in bodies
    ]
    assert reads == []


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s


def test_wait_for_gives_up_after_the_start_timeout(monkeypatch):
    module, _ = _load(CONTAINER, monkeypatch)
    clock = _Clock()
    state = {"server": "addr"}  # the trainer never marks itself up
    ok = module.wait_for(state, ("server", "trainer_up"), 15 * 60, sleep=clock.sleep, clock=clock)
    assert not ok
    assert 15 * 60 < clock.now <= 15 * 60 + 5


def test_wait_for_returns_once_everything_is_up(monkeypatch):
    module, _ = _load(CONTAINER, monkeypatch)
    clock = _Clock()
    state: dict = {}

    def sleep(s: float) -> None:
        clock.sleep(s)
        if clock.now >= 60:
            state.update(server="addr", trainer_up=True)

    assert module.wait_for(state, ("server", "trainer_up"), 900, sleep=sleep, clock=clock)
    assert clock.now == 60


def test_wait_for_stops_when_the_caller_dies(monkeypatch):
    module, _ = _load(CONTAINER, monkeypatch)
    clock = _Clock()
    assert not module.wait_for({}, ("trainer_up",), 900, alive=lambda: False, clock=clock)
    assert clock.now == 0


def test_grpo_runs_vllm_and_the_trainer_over_localhost(monkeypatch):
    module, declared = _load(CONTAINER, monkeypatch)
    assert declared["grpo_job"]["gpu"] == "H200:2"
    serve = module.vllm_command("Qwen/Qwen3-4B-Instruct-2507")
    assert serve[0] == "/opt/vllm/bin/vllm" and serve[serve.index("--host") + 1] == "127.0.0.1"
    cmd = module.trainer_command("r", "grpo/grpo-smoke.yaml", None, None)
    assert "--rollout_server_url=http://127.0.0.1:8000" in cmd
    assert "--model_name_or_path" not in cmd and "--resume_from_checkpoint" not in cmd
    cmd = module.trainer_command("r", "c.yaml", "/mnt/halo/outputs/sft/merged", "/x/checkpoint-5")
    assert "--model_name_or_path=/mnt/halo/outputs/sft/merged" in cmd
    assert "--resume_from_checkpoint=/x/checkpoint-5" in cmd


def test_adapter_dir_picks_the_last_checkpoint(monkeypatch, tmp_path):
    module, _ = _load(CONTAINER, monkeypatch)
    for step in (5, 10, 200):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        if step != 200:  # a checkpoint without an adapter is skipped
            (d / "adapter_config.json").write_text("{}")
    assert module.adapter_dir(tmp_path) == tmp_path / "checkpoint-10"
    (tmp_path / "adapter_config.json").write_text("{}")
    assert module.adapter_dir(tmp_path) == tmp_path


def test_adapter_dir_fails_loudly_without_an_adapter(monkeypatch, tmp_path):
    module, _ = _load(CONTAINER, monkeypatch)
    with pytest.raises(FileNotFoundError):
        module.adapter_dir(tmp_path)


def test_eval_runs_against_the_local_vllm(monkeypatch):
    module, declared = _load(CONTAINER, monkeypatch)
    assert declared["eval_job"]["gpu"] == "H100"
    cmd = module.eval_command("/mnt/halo/outputs/sft/merged", "dev.jsonl", "e1", 0, 16, 0)
    assert "--judge" not in cmd  # judged afterwards with rejudge.py
    assert "--base-url http://127.0.0.1:8000/v1" in cmd and "--resume" in cmd
    assert "--data /mnt/halo/data/eval/dev.jsonl" in cmd and "--out /mnt/halo/evals/e1" in cmd
    assert "--limit" not in cmd and "--price" not in cmd  # localhost is not metered
    assert "--limit 5" in module.eval_command("m", "d", "e", 0, 4, 5)
    v2 = module.eval_command("m", "d", "e", 0, 4, 0, "v2", "v2")
    assert "--lookup v2 --prompt v2" in v2 and "model2vec" in v2
    assert "--lookup" not in module.eval_command("m", "d", "e", 0, 4, 0)


def test_outputs_reach_the_bucket_even_when_the_job_dies(monkeypatch):
    """SFT used to copy to the bucket only after a clean finish: a crash or Modal's timeout left
    every checkpoint on the volume alone. `_synced` copies on a timer and again on any exit."""
    module, _ = _load(CONTAINER, monkeypatch)
    calls: list[tuple[str, str]] = []
    with (
        pytest.raises(RuntimeError),
        module._synced("outputs/r", "r", every=0.01, sync=lambda a, b: calls.append((a, b))),
    ):
        import time

        time.sleep(0.1)
        raise RuntimeError("trainer died")
    assert len(calls) >= 2 and set(calls) == {("outputs/r", "r")}


def test_sft_resumes_from_a_checkpoint(monkeypatch):
    module, _ = _load(CONTAINER, monkeypatch)
    assert "--resume_from_checkpoint" not in module.sft_command("r", "sft/x.yaml", None)
    cmd = module.sft_command("r", "sft/x.yaml", "/mnt/halo/outputs/r/checkpoint-25")
    assert cmd.endswith("--resume_from_checkpoint=/mnt/halo/outputs/r/checkpoint-25")


def test_paid_gpu_jobs_never_retry_and_sync_through_one_path(monkeypatch):
    _, declared = _load(CONTAINER, monkeypatch)
    for name in ("sft_job", "merge_job", "grpo_job", "eval_job"):
        assert declared[name].get("retries") == 0, name
    source = TRAIN.read_text()
    for job in ("def sft_job", "def grpo_job", "def eval_job"):
        body = source.split(job, 1)[1].split("\n@app.", 1)[0]
        assert "_synced(" in body, job


def test_judge_projection_refuses_a_run_the_cap_cannot_cover(monkeypatch):
    module, _ = _load(CONTAINER, monkeypatch)
    main = (TRAIN.parents[1] / "grpo" / "grpo-main.yaml").read_text()
    projected, cap = module.judge_projection(main)  # 300 steps x 8 episodes x $0.0008 x 2
    assert cap == 12.0 and projected == pytest.approx(3.84)
    assert module.judge_projection(main, max_steps=150)[0] == pytest.approx(1.92)
    small = main.replace("max_spend: 12.0", "max_spend: 1.0")
    with pytest.raises(SystemExit, match="REFUSED: judge projection"):
        module.judge_projection(small)
    assert module.judge_projection("max_steps: 10\n") == (0.0, 0.0)  # no judge configured


def test_grpo_main_has_no_white_circle_reward_and_keeps_every_checkpoint():
    main = (TRAIN.parents[1] / "grpo" / "grpo-main.yaml").read_text()
    assert "source: whitecircle" not in main
    assert "save_steps: 25" in main and "save_total_limit: 12" in main


def test_merge_paths_for_the_final_adapter_or_a_chosen_checkpoint(monkeypatch, tmp_path):
    module, _ = _load(CONTAINER, monkeypatch)
    for step in (25, 50):
        (tmp_path / f"checkpoint-{step}").mkdir()
        (tmp_path / f"checkpoint-{step}" / "adapter_config.json").write_text("{}")
    assert module.merge_paths(tmp_path) == (tmp_path / "checkpoint-50", tmp_path / "merged")
    assert module.merge_paths(tmp_path, 25) == (tmp_path / "checkpoint-25", tmp_path / "merged-25")
    with pytest.raises(FileNotFoundError):
        module.merge_paths(tmp_path, 75)


def test_grpo_bounds_the_trajectory_length(monkeypatch):
    """An unbounded SFT v2 rollout reached ~150k tokens and OOMed training (Dec 5)."""
    module, _ = _load(CONTAINER, monkeypatch)
    assert module.GRPO_MAX_LEN == 32768
    source = TRAIN.read_text()
    assert '"--max-model-len", str(GRPO_MAX_LEN)' in source
    main = (TRAIN.parents[1] / "grpo" / "grpo-main.yaml").read_text()
    assert "rollout_max_episode_tokens: 8192" in main


def test_max_steps_override_reaches_the_trainer(monkeypatch):
    module, _ = _load(CONTAINER, monkeypatch)
    assert "--max_steps=150" in module.trainer_command("r", "c.yaml", None, None, 150)
    assert "--max_steps" not in module.trainer_command("r", "c.yaml", None, None)


def test_the_trainer_is_stopped_when_the_judge_writes_the_stop_file(monkeypatch, tmp_path):
    module, _ = _load(CONTAINER, monkeypatch)
    stop = tmp_path / "judge-spend.json.stop"
    stop.write_text("judge spend cap $12 reached")
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="stopped by the RL judge: judge spend cap"):
        module._run_until_stop("sleep 30", stop, every=0, cwd=str(tmp_path))
    module._run_until_stop("true", tmp_path / "absent.stop", every=0, cwd=str(tmp_path))


def test_a_restarted_grpo_job_resumes_from_its_last_checkpoint(monkeypatch, tmp_path):
    """Modal preempted grpo-main-v1 and restarted it with the same input; the trainer then refused
    the non-empty output_dir (Dec 5). A restart resumes, or sets a checkpoint-less attempt aside."""
    module, _ = _load(CONTAINER, monkeypatch)
    out = tmp_path / "grpo-main"
    assert module.restart_point(out) is None  # first start: nothing there
    (out / "completions").mkdir(parents=True)
    assert module.restart_point(out) is None and not out.exists()
    assert len(list(tmp_path.glob("grpo-main.attempt-*"))) == 1
    for step in (25, 50, 75):
        d = out / f"checkpoint-{step}"
        d.mkdir(parents=True)
        if step != 75:  # a checkpoint cut off before its trainer state is skipped
            (d / "trainer_state.json").write_text("{}")
    assert module.restart_point(out) == str(out / "checkpoint-50")


def test_ifeval_runs_lm_eval_from_its_venv_against_the_local_vllm(monkeypatch):
    local, _ = _load(CONTAINER, monkeypatch)
    cmd = local.ifeval_commands("/mnt/halo/outputs/x/merged-300", "/mnt/halo/evals/r/candidate", 20)
    assert cmd[0] == "/opt/lmeval/bin/lm_eval"
    margs = cmd[cmd.index("--model_args") + 1]
    assert f"base_url=http://127.0.0.1:{local.PORT}/v1/chat/completions" in margs
    assert "--apply_chat_template" in cmd and cmd[cmd.index("--limit") + 1] == "20"
    assert cmd[cmd.index("--output_path") + 1] == "/mnt/halo/evals/r/candidate"


def test_regress_runs_every_model_against_the_local_vllm(monkeypatch):
    module, declared = _load(CONTAINER, monkeypatch)
    assert declared["regress_job"].get("retries") == 0
    body = TRAIN.read_text().split("def regress_job", 1)[1].split("\n@app.", 1)[0]
    assert "_synced(" in body and "complete(" in body
    assert set(module.REGRESS_MODELS) == {"base", "sft-v2", "rl-300", "sft-v3", "rl-v2-75"}
    cmd = module.regress_command("rl-300", "/m", "/mnt/halo/evals/r/rl-300", "gsm8k,bfcl", 10)
    assert cmd[cmd.index("--base-url") + 1] == f"http://127.0.0.1:{module.PORT}/v1"
    assert cmd[cmd.index("--lm-eval-bin") + 1] == "/opt/lmeval/bin/lm_eval"
    assert cmd[-2:] == ["--limit", "10"]
    assert "--limit" not in module.regress_command("b", "/m", "/o", "gsm8k")
