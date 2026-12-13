"""Eval guardrails: contamination audit, multi-seed table, IFEval comparison (no network)."""

import json

from guardrails import contamination, ifeval, seeds
from memory_agent.schema import SourceRef, dump_episodes, load_episodes

FIXTURES = "fixtures/episodes.jsonl"


def _with_persona(episode, persona, new_id=None):
    return episode.model_copy(
        update={"source": SourceRef(persona=persona), "id": new_id or episode.id}
    )


def _write_splits(tmp_path, train, test):
    dump_episodes(train, tmp_path / "episodes_train.jsonl")
    dump_episodes(test, tmp_path / "episodes_test.jsonl")


def test_contamination_passes_disjoint_splits(tmp_path):
    eps = load_episodes(FIXTURES)
    train = [_with_persona(e, "p-train") for e in eps[:2]]
    test = [_with_persona(e, "p-test") for e in eps[2:]]
    _write_splits(tmp_path, train, test)
    report = contamination.audit(tmp_path, min_words=5)
    (row,) = report["splits"]
    assert row["split"] == "test" and row["episodes"] == 2
    assert report["passed"], row


def test_contamination_catches_a_copied_episode(tmp_path):
    eps = load_episodes(FIXTURES)
    train = [_with_persona(e, "p-train") for e in eps[:2]]
    leaked = _with_persona(eps[0], "p-train", new_id="leaked")
    test = [_with_persona(e, "p-test") for e in eps[2:]] + [leaked]
    _write_splits(tmp_path, train, test)
    report = contamination.audit(tmp_path, min_words=5)
    (row,) = report["splits"]
    assert not report["passed"]
    assert row["shared_personas"] == 1
    assert row["exact_turns"] > 0
    assert row["near_episodes"] >= 1
    assert row["answer_key_collisions"] >= 1
    assert "FAIL" in contamination.render_markdown(report)


def test_contamination_ignores_boilerplate_turns(tmp_path):
    eps = load_episodes(FIXTURES)
    # The same episode text under three train personas makes every turn boilerplate.
    train = [_with_persona(eps[0], f"p{i}", new_id=f"t{i}") for i in range(3)]
    test = [_with_persona(eps[0], "p-test", new_id="x")]
    _write_splits(tmp_path, train, test)
    report = contamination.audit(tmp_path, min_words=5, generic_personas=3)
    (row,) = report["splits"]
    assert row["exact_turns"] == 0 and row["generic_turns_skipped"] > 0


def test_seeds_run_and_table(tmp_path):
    out = tmp_path / "runs"
    seeds.main(
        [
            "run",
            "--name",
            "heur",
            "--data",
            FIXTURES,
            "--out",
            str(out),
            "--seeds",
            "0",
            "1",
            "--",
            "--model",
            "heuristic",
        ]
    )
    seeds.main(
        [
            "run",
            "--name",
            "heur2",
            "--data",
            FIXTURES,
            "--out",
            str(out),
            "--seeds",
            "0",
            "1",
            "--",
            "--model",
            "heuristic",
        ]
    )
    result = seeds.table(seeds._expand([out]), "heur", tmp_path / "res", n_boot=200)
    s = result["runs"][0]
    assert s["seeds"] == ["0", "1"] and s["episodes"] == 4
    assert s["seeds_identical"]
    ms = s["stats"]["memscore"]
    assert ms["ci95"][0] <= ms["mean"] <= ms["ci95"][1]
    (cmp,) = result["comparisons"]
    assert cmp["delta"]["memscore"]["delta"] == 0
    md = (tmp_path / "res" / "results.md").read_text()
    assert "| heur |" in md and "Change vs heur" in md


def test_seeds_detects_a_real_difference(tmp_path):
    base = seeds.Run("base")
    better = seeds.Run("better")
    for seed in ("0", "1", "2"):
        base.counts[seed] = {f"e{i}": {"recall": [i % 2, 1]} for i in range(60)}
        better.counts[seed] = {f"e{i}": {"recall": [1, 1]} for i in range(60)}
        base.leaks[seed] = better.leaks[seed] = 0
    d = seeds.compare(better, base, n_boot=500)["delta"]["memscore"]
    assert abs(d["delta"] - 0.5) < 1e-9 and d["ci95"][0] > 0 and d["p"] < 0.01


def _samples(path, strict):
    path.mkdir(parents=True)
    with open(path / "samples_ifeval_2026.jsonl", "w") as f:
        for i, ok in enumerate(strict):
            f.write(
                json.dumps(
                    {
                        "doc_id": i,
                        "prompt_level_strict_acc": ok,
                        "inst_level_strict_acc": [ok, True],
                        "prompt_level_loose_acc": ok,
                        "inst_level_loose_acc": [ok, True],
                    }
                )
                + "\n"
            )


def test_ifeval_compare_gates_a_regression(tmp_path):
    _samples(tmp_path / "base", [True] * 80 + [False] * 20)
    _samples(tmp_path / "candidate", [True] * 70 + [False] * 30)
    assert ifeval.compare(tmp_path, tolerance=2.0) == 1
    result = json.loads((tmp_path / "ifeval.json").read_text())
    assert result["flips"] == {"lost": 10, "won": 0, "mcnemar_p": ifeval.mcnemar_exact(10, 0)}
    assert abs(result["metrics"]["inst_level_strict_acc"]["delta"] + 0.05) < 1e-9
    assert ifeval.compare(tmp_path, tolerance=15.0) == 0


def test_ifeval_commands():
    cmd = ifeval.lm_eval_args(
        "hf", "me/adapter", "out", base_model="Qwen/Q", lora=True, device="mps", limit=5
    )
    assert "pretrained=Qwen/Q,peft=me/adapter,dtype=bfloat16" in cmd
    assert cmd[-2:] == ["--limit", "5"] and "--log_samples" in cmd
    cmd = ifeval.lm_eval_args("openai", "qwen", "out", base_url="http://localhost:8080/v1/")
    assert any("base_url=http://localhost:8080/v1/chat/completions" in a for a in cmd)
    assert ifeval._hours("90m") == 1.5 and ifeval.mcnemar_exact(0, 0) == 1.0
