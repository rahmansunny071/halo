"""modal/launch.py starts `modal run --detach` in its own session, so the run outlives the agent.

A fake `modal` on PATH stands in for the CLI: nothing reaches Modal.
"""

from __future__ import annotations

import importlib.util
import os
import stat
import time
from pathlib import Path

LAUNCH = Path(__file__).resolve().parents[1] / "modal" / "launch.py"


def _module():
    spec = importlib.util.spec_from_file_location("modal_launch", LAUNCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_run_is_detached_and_in_its_own_session(tmp_path, monkeypatch):
    fake = tmp_path / "bin" / "modal"
    fake.parent.mkdir()
    fake.write_text(
        '#!/bin/bash\necho "args: $*"\n'
        "python3 -c 'import os; print(\"sid\", os.getsid(0))'\n"
        'echo "OK: modal training job 12.87 <= 190.00 left"\n'
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    launch = _module()
    log = launch.launch("sft-x", "sft", ["--run", "sft-x", "--hours", "3"], log_dir=tmp_path)
    for _ in range(100):
        if "OK: modal" in log.read_text():
            break
        time.sleep(0.05)
    text = log.read_text()
    assert "args: run --detach modal/train.py::sft --run sft-x --hours 3" in text
    sid = int(next(line for line in text.splitlines() if line.startswith("sid")).split()[1])
    assert sid != os.getsid(0)  # a session restart here does not reach it
    assert launch.guard_verdict(text).startswith("OK: modal")


def test_a_refusal_from_an_earlier_launch_is_not_read_as_this_one():
    launch = _module()
    old = "=== earlier\nREFUSED: modal training job 300 > 190\n"
    new = "=== now\nOK: modal training job 12 <= 190\n"
    assert launch.guard_verdict((old + "\n" + new).rsplit("\n=== ", 1)[-1]).startswith("OK")
