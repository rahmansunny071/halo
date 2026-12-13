"""Launch a paid Modal run so that it outlives the agent session that starts it.

    python modal/launch.py <name> <entrypoint> [entrypoint args...]
    python modal/launch.py sft-v1 sft --run sft-v1 --hours 3
    python modal/launch.py grpo-main grpo --run grpo-main --config grpo/grpo-main.yaml --hours 16

A plain ``modal run`` started from an agent's shell dies with the session, and Modal then stops the
app and the job with it (a teacher run was lost this way). Here
``modal run --detach`` keeps the app running if its client goes away, and the client runs in its
own session (``start_new_session``), so the launcher's start watch, its desktop alert and the log
survive a session restart too. The log is ``~/.halo-budget/runs/<name>.log``. This waits until the
budget guard has answered and prints its line, so a refusal is seen at once.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = Path.home() / ".halo-budget" / "runs"
GUARD_WAIT = 120  # seconds to wait for the budget guard's verdict in the log


def command(entrypoint: str, args: list[str]) -> list[str]:
    return ["modal", "run", "--detach", f"modal/train.py::{entrypoint}", *args]


def guard_verdict(text: str) -> str | None:
    """The budget guard's line ("OK: ..." or "REFUSED: ...") once the log has it."""
    for line in text.splitlines():
        if line.startswith(("OK: modal", "REFUSED: modal")):
            return line
    return None


def launch(name: str, entrypoint: str, args: list[str], log_dir: Path = LOG_DIR) -> Path:
    log = log_dir / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"\n=== {time.strftime('%F %T')} {' '.join(command(entrypoint, args))}\n")
        f.flush()
        subprocess.Popen(
            command(entrypoint, args),
            cwd=AGENT_DIR,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return log


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__)
        return 2
    name, entrypoint, args = argv[0], argv[1], argv[2:]
    log = launch(name, entrypoint, args)
    print(f"launched detached; log: {log}")
    deadline = time.time() + GUARD_WAIT
    while time.time() < deadline:
        verdict = guard_verdict(log.read_text().rsplit("\n=== ", 1)[-1])  # this launch only
        if verdict:
            print(verdict)
            return 1 if verdict.startswith("REFUSED") else 0
        time.sleep(2)
    print(f"no budget guard line after {GUARD_WAIT} s: read the log before assuming it runs")
    return 1


if __name__ == "__main__":
    sys.exit(main())
