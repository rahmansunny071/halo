"""The eval, its wrapper's result block and the contamination check run without convomem-arena.

convomem-arena is only the ConvoMem loader for building data (the `data` extra); scoring a model
must not need it.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

BLOCKED = """
import sys
sys.modules["convomem_arena"] = None  # any import of it raises ImportError
import eval
import guardrails.contamination
import guardrails.data_quality
import memory_agent.result_block
summary = eval.main(["--model", "heuristic", "--data", "fixtures/episodes.jsonl"])
assert summary["episodes"] == 4
print("ok")
"""


def test_eval_and_contamination_import_without_convomem_arena():
    proc = subprocess.run(
        [sys.executable, "-c", BLOCKED], cwd=HERE, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")
