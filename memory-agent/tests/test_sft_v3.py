"""CPU tests for the SFT v3 pipeline (sft/v3) and the RL v3 dataset build; no model calls."""

import json
import random
import shlex
from pathlib import Path

import pytest

import budget
from sft.v3 import build, contamination, ifcheck, selfdistill, teacher_rollout

TEACHER = teacher_rollout.TEACHER


def _ep(eid: str, category: str = "user_facts", evidence: int = 1) -> dict:
    return {
        "schema_version": 1, "id": eid, "split": "train", "sessions": [], "probes": [],
        "convomem_category": category,
        "source": {"convomem_items": [f"{category}/{evidence}_evidence/x.json#1"]},
    }  # fmt: skip


def _convo(final: str, miss_then_search: bool = False) -> list[dict]:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    if miss_then_search:
        call = {"id": "c1", "type": "function",
                "function": {"name": "memory_search",
                             "arguments": '{"query": "city"}'}}  # fmt: skip
        fn2 = {**call["function"], "arguments": '{"query": "x"}'}
        call2 = {**call, "id": "c2", "function": fn2}
        msgs += [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": "No matching notes. Stored keys: home_city"},
            {"role": "assistant", "content": "", "tool_calls": [call2]},
            {"role": "tool", "content": "home_city: Austin"},
        ]
    return msgs + [{"role": "assistant", "content": final}]


def _run(eid: str, objective: float, probes: list[tuple], stage_agent: str = TEACHER) -> dict:
    """probes: (probe_id, category, passed, miss_then_search)."""
    session = [{"role": "system", "content": "sys"}, {"role": "user", "content": f"talk {eid}"},
               {"role": "assistant", "content": "DONE"}]  # fmt: skip
    convos = [session] + [_convo(f"FINAL: answer {eid} {p[0]}", p[3]) for p in probes]
    return {
        "episode_id": eid, "agent": stage_agent,
        "reward": {"objective": objective, "leak": 0.0},
        "results": [{"probe_id": p[0], "category": p[1], "passed": p[2], "leaked": False}
                    for p in probes],
        "conversations": convos,
        "stats": {"api_prompt_tokens": 50_000, "tokens_read": 50_000, "completion_tokens": 5_000},
    }  # fmt: skip


def _write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# ------------------------------------------------------------------ teacher_rollout


def test_sampled_is_eval_pys_seeded_sample() -> None:
    eps = [_ep(f"e{i}") for i in range(50)]
    assert teacher_rollout.sampled(eps, 10, 2) == random.Random(2).sample(eps, 10)


def test_update_chain_needs_three_changes() -> None:
    assert teacher_rollout.chain_evidence(_ep("a", "changing_facts", 5)) == 5
    assert teacher_rollout.is_update_chain(_ep("a", "changing_facts", 3))
    assert not teacher_rollout.is_update_chain(_ep("a", "changing_facts", 2))
    assert not teacher_rollout.is_update_chain(_ep("a", "user_facts", 6))


def test_missed_then_gave_up_only_on_a_failed_probe_after_a_miss() -> None:
    assert teacher_rollout.missed_then_gave_up(_run("a", 0.5, [("p", "recall", False, True)]))
    assert not teacher_rollout.missed_then_gave_up(_run("a", 1.0, [("p", "recall", True, True)]))
    assert not teacher_rollout.missed_then_gave_up(_run("a", 0.5, [("p", "recall", False, False)]))


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(budget, "LEDGER", path)
    return path


def _train(tmp_path: Path, n: int = 40) -> Path:
    eps = [_ep(f"e{i}", "changing_facts" if i % 4 == 0 else "user_facts", 4) for i in range(n)]
    return _write(tmp_path / "train.jsonl", eps)


def test_plan_needs_a_pilot_and_prints_lookup_v2_commands(
    tmp_path: Path, ledger: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["plan", "--train", str(_train(tmp_path)), "--out-root", str(tmp_path / "r"),
            "--cap", "80"]  # fmt: skip
    assert teacher_rollout.main(argv) == 0  # the pilot alone needs no projection
    cmd = shlex.split([x for x in capsys.readouterr().out.splitlines() if "eval.py" in x][0])
    for flag, value in (("--lookup", "v2"), ("--provider", "baseten"), ("--purpose", "teacher"),
                        ("--limit", "20"), ("--max-spend", "80.00")):  # fmt: skip
        assert cmd[cmd.index(flag) + 1] == value
    assert "--resume" in cmd
    assert teacher_rollout.main([*argv, "--stages", "pilot", "unhinted"]) == 1  # no pilot yet


def test_stages_cover_train_once_and_hinted_runs_the_rest(tmp_path: Path) -> None:
    train = _train(tmp_path, 1100)
    stages = teacher_rollout.prepare(train, tmp_path / "r")
    rest = teacher_rollout.read_jsonl(stages["hinted"].data)
    first = {e["id"] for e in teacher_rollout.sampled(teacher_rollout.read_jsonl(train), 1000, 2)}
    assert len(rest) == 100 and not first & {e["id"] for e in rest}
    assert stages["hinted"].hint == stages["second"].hint == "proactive+lookup"
    assert stages["second"].temperature == 0.7 and stages["second"].episodes == 1100
    assert stages["targeted"].episodes == 275  # every 4th episode is a 4-change chain


def test_run_refuses_a_stage_projected_past_the_cap(
    tmp_path: Path, ledger: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "r"
    train = _train(tmp_path)
    _write(root / "pilot" / "episodes.jsonl", [_run(f"e{i}", 1.0, []) for i in range(20)])
    # 50k in x $0.10/M + 5k out x $0.50/M = $0.0075 per episode at Baseten prices
    assert teacher_rollout.per_episode(root, "baseten") == pytest.approx(0.0075)
    argv = ["plan", "--train", str(train), "--out-root", str(root), "--stages", "second"]
    assert teacher_rollout.main([*argv, "--cap", "1"]) == 0  # 40 x 0.0075 = $0.30 fits
    assert teacher_rollout.main([*argv, "--cap", "0.25"]) == 1
    assert "nothing shrunk" in capsys.readouterr().err


def test_cap_counts_ledger_spend_since_the_start(tmp_path: Path, ledger: Path) -> None:
    root = tmp_path / "r"
    budget.record("baseten", 5.0, "before", "teacher")
    assert teacher_rollout.spent("baseten", root) == 0.0  # baseline taken here
    budget.record("baseten", 2.5, "model call", "teacher")
    budget.record("baseten", 9.0, "other work", "serving")
    assert teacher_rollout.spent("baseten", root) == pytest.approx(2.5)
    with pytest.raises(SystemExit):
        teacher_rollout.spent("nebius", root)


def test_lookup_hint_is_teacher_only_and_combined() -> None:
    from memory_agent.agents import TEACHER_HINTS

    assert TEACHER_HINTS["proactive+lookup"].startswith(TEACHER_HINTS["proactive"])
    assert "search your memory again" in TEACHER_HINTS["lookup"]


# ------------------------------------------------------------------ ifcheck


@pytest.mark.parametrize(
    ("gt", "constraint", "reply", "ok"),
    [
        ({"func_name": "validate_lowercase"}, "", "all lower here", True),
        ({"func_name": "validate_lowercase"}, "", "Not lower", False),
        ({"func_name": "validate_no_commas"}, "", "a, b", False),
        ({"func_name": "verify_paragraph_count", "N": 2}, "", "one\n* * *\ntwo", True),
        ({"func_name": "validate_word_constraint", "N": 3}, "at least 3 words", "a b c", True),
        ({"func_name": "validate_word_constraint", "N": 3}, "less than 3 words", "a b c", False),
        ({"func_name": "validate_json_format"}, "", '```json\n{"a": 1}\n```', True),
        ({"func_name": "validate_title"}, "", "<<My Title>>\nbody", True),
        ({"func_name": "verify_bullet_points", "N": 2}, "", "* one\n* two", True),
        ({"func_name": "validate_end", "end_phrase": "Bye?"}, "", "x Bye?", True),
        ({"func_name": "validate_two_responses"}, "", "one\n******\ntwo", True),
        ({"func_name": "validate_response_language", "language": "de"}, "", "hallo", None),
        ({"func_name": "validate_word_constraint", "N": 3}, "around 3 words", "a b c", None),
        ({"func_name": "validate_word_constraint", "N": 3, "quantifier": "at most"},
         "Answer with at least / around / at most {N} words", "a b c", True),
        ({"func_name": "validate_word_constraint", "N": 3},
         "Answer with at least / around / at most {N} words", "a b c", None),
        ({"func_name": "validate_choice", "options": "I know or I do not"}, "", "I know.", True),
        ({"func_name": "validate_choice", "options": "yes or no"}, "", "maybe", False),
        ({"func_name": "validate_repeat_prompt",
          "original_prompt": "Name a fruit.\nFirst, repeat the request without change"},
         "", "Name a fruit.\nApple", True),
        ({"func_name": "validate_sections", "N": 2, "section_splitter": "Section:"}, "",
         "Section: 1\na\nSection: 2\nb", True),
    ],
)  # fmt: skip
def test_ifcheck(gt: dict, constraint: str, reply: str, ok: bool | None) -> None:
    assert ifcheck.check(gt, constraint, reply) is ok


# ------------------------------------------------------------------ contamination + selfdistill


def test_index_hits_exact_and_13_gram_overlap(tmp_path: Path) -> None:
    idx = contamination.Index()
    long = "write a short poem about the sea in exactly four lines and do not use any commas at all"
    idx.add("ifeval", [long, "What is 2+2?"])
    assert idx.hit("what is 2 + 2")
    assert idx.hit("Please " + long.upper() + " thanks")
    assert not idx.hit("write a short poem about the mountains please")
    path = tmp_path / "i.json.gz"
    idx.save(path)
    again = contamination.Index.load(path)
    assert again.hit("What is 2+2?") and again.sources == {"ifeval": 2}


def test_index_reads_memscore_test_episodes(tmp_path: Path) -> None:
    ep = {"sessions": [{"turns": [{"text": "I moved to Kansas City last spring for my new job "
                                            "at the hospital downtown near the river"}]}],
          "probes": [{"question": "Which city should I search for a new dentist in?"}]}  # fmt: skip
    path = _write(tmp_path / "episodes_test.jsonl", [ep])
    texts = list(contamination.episode_texts(path))
    assert len(texts) == 2


def _if_fixture(tmp_path: Path) -> tuple[Path, Path]:
    ife = [
        {"messages": json.dumps([{"role": "user", "content": f"Describe topic {i} in lowercase."}]),
         "ground_truth": json.dumps({"func_name": "validate_lowercase"}),
         "constraint": "all lowercase"} for i in range(6)
    ] + [{"messages": [{"role": "user", "content": "Say hi in German."}],
          "ground_truth": {"func_name": "validate_response_language"}, "constraint": "German"}]
    gsm = [{"question": f"Tom has {i} apples and buys 2. How many?", "answer": f"... #### {i + 2}"}
           for i in range(4)]  # fmt: skip
    return _write(tmp_path / "ife.jsonl", ife), _write(tmp_path / "gsm.jsonl", gsm)


def test_prompts_drop_unverifiable_and_contaminated(tmp_path: Path) -> None:
    ife, gsm = _if_fixture(tmp_path)
    idx = contamination.Index()
    idx.add("gsm8k-test", ["Tom has 0 apples and buys 2. How many?"])
    idx_path = tmp_path / "idx.json.gz"
    idx.save(idx_path)
    out = tmp_path / "prompts.jsonl"
    selfdistill.main(["prompts", "--fixtures", str(ife), str(gsm), "--index", str(idx_path),
                      "--n-if", "10", "--n-math", "10", "--out", str(out)])  # fmt: skip
    rows = teacher_rollout.read_jsonl(out)
    assert sum(r["source"] == "ifeval-like" for r in rows) == 6  # German row: no checker
    assert sum(r["source"] == "gsm8k-train" for r in rows) == 3  # one equals a test question
    assert all(r["license"] in ("odc-by-1.0", "mit") for r in rows)
    with pytest.raises(SystemExit):
        selfdistill.main(["prompts", "--fixtures", str(ife), str(gsm), "--out", str(out)])


def test_filter_keeps_only_verified_answers(tmp_path: Path) -> None:
    rows = [
        {"id": "g1", "source": "gsm8k-train", "prompt": "q", "gold": "1,200", "answer": "so 1200."},
        {"id": "g2", "source": "gsm8k-train", "prompt": "q", "gold": "7", "answer": "it is 8"},
        {"id": "i1", "source": "ifeval-like", "prompt": "p", "constraint": "",
         "ground_truth": {"func_name": "validate_lowercase"}, "answer": "fine"},
        {"id": "i2", "source": "ifeval-like", "prompt": "p", "constraint": "",
         "ground_truth": {"func_name": "validate_lowercase"}, "answer": "Bad"},
        {"id": "i3", "source": "ifeval-like", "prompt": "p", "constraint": "",
         "ground_truth": {"func_name": "validate_lowercase"}, "answer": None},
    ]  # fmt: skip
    out = tmp_path / "general.jsonl"
    selfdistill.main(["filter", "--answers", str(_write(tmp_path / "a.jsonl", rows)),
                      "--out", str(out)])  # fmt: skip
    kept = teacher_rollout.read_jsonl(out)
    assert [r["id"] for r in kept] == ["g1", "i1"]
    assert kept[0]["tools"] == [] and kept[0]["category"] == "general"
    assert kept[0]["generated_with"] == ["Qwen/Qwen3-4B-Instruct-2507"]


def test_generate_resumes_and_skips_cut_off_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = _write(tmp_path / "p.jsonl", [{"id": f"x{i}", "prompt": f"p{i}"} for i in range(3)])
    out = _write(tmp_path / "a.jsonl", [{"id": "x0", "answer": "done before"}])
    calls = []
    monkeypatch.setattr(selfdistill, "chat", lambda url, m, p: calls.append(p) or f"ans {p}")
    selfdistill.main(["generate", "--prompts", str(prompts), "--base-url", "http://x/v1",
                      "--out", str(out)])  # fmt: skip
    assert sorted(calls) == ["p1", "p2"] and len(teacher_rollout.read_jsonl(out)) == 3


# ------------------------------------------------------------------ build


def _stage(root: Path, name: str, runs: list[dict], lookup: str = "v2", prompt: str = "v2") -> Path:
    _write(root / name / "episodes.jsonl", runs)
    (root / name / "run.json").write_text(json.dumps({"lookup": lookup, "prompt": prompt}))
    return root / name


def test_build_best_of_two_boost_and_general_share(tmp_path: Path) -> None:
    train = _write(tmp_path / "train.jsonl",
                   [_ep("a"), _ep("b", "changing_facts", 4), _ep("c")])  # fmt: skip
    s1 = _stage(tmp_path, "unhinted", [
        _run("a", 0.5, [("p1", "recall", True, False), ("p2", "update", False, False)]),
        _run("b", 0.5, [("u1", "update", True, False), ("p2", "recall", False, False)]),
        _run("c", 0.5, [("r1", "recall", True, True)]),
    ])  # fmt: skip
    s2 = _stage(tmp_path, "second", [
        _run("a", 1.0, [("p1", "recall", True, False), ("p2", "update", True, False)]),
        _run("b", 0.5, [("u1", "update", True, False), ("p2", "recall", False, False)]),
    ])  # fmt: skip
    general = _write(tmp_path / "general.jsonl", [
        selfdistill.to_sft_row({"id": f"g{i}", "prompt": f"general prompt {i}"}, "answer")
        for i in range(20)
    ])  # fmt: skip
    out = tmp_path / "v3.jsonl"
    stats = build.build(build.argparse.Namespace(
        runs=[s1, s2], train=train, general=general, general_share=0.25, index=None,
        no_index=True, probe_categories=["proactive", "update", "recall"], seed=0, out=out,
        lookup="v2", prompt="v2",
    ))  # fmt: skip
    rows = teacher_rollout.read_jsonl(out)
    # a: best run (1.0, from `second`) whole: session + 2 probes; b: u1 once; c: r1
    assert stats["episodes_kept_whole"] == 1
    assert stats["boosted"] == {"update chain": 1, "searched again after a miss": 1}
    assert stats["memory_rows"] == 3 + 1 + 1 + 2
    assert stats["general_rows"] == round(0.25 / 0.75 * 7) == 2
    assert sum(r["category"] == "general" for r in rows) == 2
    assert len({tuple(r) for r in rows}) == 1  # one schema for the HF JSON loader


def test_build_refuses_runs_outside_train_and_other_models(tmp_path: Path) -> None:
    train = _write(tmp_path / "train.jsonl", [_ep("a")])
    ns = {"train": train, "general": None, "general_share": 0.15, "index": None,
          "no_index": True, "probe_categories": ["recall"], "seed": 0,
          "lookup": "v2", "prompt": "v2",
          "out": tmp_path / "o.jsonl"}  # fmt: skip
    test_run = _stage(tmp_path, "s1", [_run("zz", 1.0, [])])
    with pytest.raises(SystemExit):
        build.build(build.argparse.Namespace(runs=[test_run], **ns))
    other = _stage(tmp_path, "s2", [_run("a", 1.0, [], stage_agent="anthropic/claude")])
    with pytest.raises(SystemExit):
        build.build(build.argparse.Namespace(runs=[other], **ns))


def test_general_rows_need_a_contamination_index(tmp_path: Path) -> None:
    train = _write(tmp_path / "train.jsonl", [_ep("a")])
    s1 = _stage(tmp_path, "s1", [_run("a", 1.0, [])])
    row = selfdistill.to_sft_row({"id": "g", "prompt": "p"}, "x")
    general = _write(tmp_path / "g.jsonl", [row])
    with pytest.raises(SystemExit):
        build.build(build.argparse.Namespace(
            runs=[s1], train=train, general=general, general_share=0.15, index=None,
            no_index=False, probe_categories=["recall"], seed=0, out=tmp_path / "o.jsonl",
            lookup="v2", prompt="v2",
        ))  # fmt: skip


def test_v3_sft_config_matches_v2_but_the_data(tmp_path: Path) -> None:
    import yaml

    here = Path(__file__).resolve().parents[1] / "sft"
    v2 = yaml.safe_load((here / "sft-memory-v2.yaml").read_text())
    v3 = yaml.safe_load((here / "sft-memory-v3.yaml").read_text())
    assert v3["dataset"] == ["/mnt/halo/data/sft/train.jsonl"]
    for k in v2:
        if k not in ("dataset", "output_dir"):
            assert v3[k] == v2[k], k


# ------------------------------------------------------------------ RL v3


def test_rl_rows_are_dataset_rows_of_train_episodes(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_rl", Path(__file__).resolve().parents[1] / "grpo" / "build_rl.py"
    )
    build_rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_rl)
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "episodes.jsonl"
    eps = [json.loads(x) for x in fixtures.read_text().splitlines() if x.strip()]
    train = _write(tmp_path / "t.jsonl", [{**e, "split": "train"} for e in eps])
    out = tmp_path / "rl.jsonl"
    assert build_rl.build(train, out) == len(eps)
    row = json.loads(out.read_text().splitlines()[0])
    assert list(row) == ["prompt", "episode"] and json.loads(row["episode"])["id"] == row["prompt"]
    _write(train, [{**eps[0], "split": "test"}])
    with pytest.raises(SystemExit):
        build_rl.build(train, out)


def test_grpo_v3_config_turns_lookup_v2_on() -> None:
    import yaml

    here = Path(__file__).resolve().parents[1] / "grpo"
    v3 = yaml.safe_load((here / "grpo-v3.yaml").read_text())
    ab = yaml.safe_load((here / "grpo-ab-category.yaml").read_text())
    rw = {**ab["environment_kwargs"]["reward_weights"], "found_abstain_penalty": 0.0}  # off
    assert v3["environment_kwargs"] == {**ab["environment_kwargs"], "lookup": "v2", "prompt": "v2",
                                        "reward_weights": rw}  # fmt: skip
    from memory_agent import lookup

    assert lookup.get("v2").embed  # the trainer needs model2vec: hfjobs installs it


def test_hf_trainer_installs_the_lookup_extra(capsys: pytest.CaptureFixture[str]) -> None:
    from hfjobs import launch

    launch.main(["grpo", "--dataset", "hf://datasets/u/d", "--hours", "1",
                 "--bucket", "hf://buckets/u/b", "--config", "grpo/grpo-v3.yaml"])  # fmt: skip
    trainer = shlex.split(capsys.readouterr().out.splitlines()[1])
    assert "import model2vec" in trainer[-1] and launch.LOOKUP_PIP in trainer[-1]


def test_build_refuses_a_stage_run_on_the_default_lookup(tmp_path: Path) -> None:
    train = _write(tmp_path / "train.jsonl", [_ep("a")])
    ns = {"train": train, "general": None, "general_share": 0.15, "index": None,
          "no_index": True, "probe_categories": ["recall"], "seed": 0,
          "lookup": "v2", "prompt": "v2",
          "out": tmp_path / "o.jsonl"}  # fmt: skip
    for stage in (_stage(tmp_path, "orig", [_run("a", 1.0, [])], lookup="original"),
                  _stage(tmp_path, "p1", [_run("a", 1.0, [])], prompt="v1"),
                  _write(tmp_path / "bare" / "episodes.jsonl", [_run("a", 1.0, [])]).parent):
        with pytest.raises(SystemExit, match="lookup/prompt"):
            build.build(build.argparse.Namespace(runs=[stage], **ns))


def test_every_teacher_stage_runs_lookup_v2(tmp_path: Path) -> None:
    stages = teacher_rollout.prepare(_train(tmp_path), tmp_path / "r")
    for stage in stages.values():
        cmd = teacher_rollout.command(stage, tmp_path / "r", "baseten", 10.0, 8)
        assert cmd[cmd.index("--lookup") + 1] == "v2", stage.name
        assert cmd[cmd.index("--prompt") + 1] == "v2", stage.name


def test_prompt_v2_is_v1_plus_the_found_note_rules() -> None:
    from memory_agent import episode
    from memory_agent.store import MemoryStore

    v1 = episode.system_message(MemoryStore(), "2026-01-02")["content"]
    v2 = episode.system_message(MemoryStore(), "2026-01-02", "v2")["content"]
    assert v1 == episode.SYSTEM_PROMPT.format(date="2026-01-02", profile="(empty)")  # default kept
    assert v2.replace(episode.FOUND_NOTE_RULES, "") == v1
    assert "FINAL: Asuncion" in v2 and v2.endswith("(empty)")


def test_eval_records_the_prompt_and_resumes_only_the_same_one(tmp_path: Path) -> None:
    import eval as ev

    args = ev.argparse.Namespace(
        model="m", data=Path("d"), seed=0, limit=None, base_url="u", teacher_hint=None,
        temperature=0.0, max_tokens=1, lookup="v2", prompt="v2",
    )  # fmt: skip
    assert ev.run_identity(args)["prompt"] == "v2"
    assert "prompt" not in ev.run_identity(ev.argparse.Namespace(**{**vars(args), "prompt": "v1"}))


def test_demo_prompt_v2_matches_python() -> None:
    import re

    from memory_agent import episode

    ts = (Path(__file__).resolve().parents[1] / "demo-app" / "src" / "memory" / "prompts.ts")
    m = re.search(r"export const FOUND_NOTE_RULES = `(.*?)`;", ts.read_text(), re.S)
    assert m and m.group(1).replace("\\`", "`") == episode.FOUND_NOTE_RULES
    assert 'PROMPT_VERSION: PromptVersion = "v1"' in ts.read_text()  # demo stays v1 for now


def test_rate_limiter_holds_the_window() -> None:
    from memory_agent.agents import RateLimiter

    now = [0.0]
    slept = []

    def sleep(d: float) -> None:
        slept.append(d)
        now[0] += d

    lim = RateLimiter(3, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        lim.wait()
    assert slept == []
    lim.wait()  # the 4th waits until the first falls out of the 60 s window
    assert now[0] == pytest.approx(60.01) and len(slept) == 1


def test_baseten_stages_are_throttled_nebius_not(tmp_path: Path) -> None:
    stage = teacher_rollout.prepare(_train(tmp_path), tmp_path / "r")["pilot"]
    b = teacher_rollout.command(stage, tmp_path / "r", "baseten", 1.0, 8)
    n = teacher_rollout.command(stage, tmp_path / "r", "nebius", 1.0, 8)
    assert b[b.index("--max-rpm") + 1] == "14" and "--max-rpm" not in n


def test_contamination_ignores_the_shared_constraint_template() -> None:
    template = "Your answer must contain a title, wrapped in double angular brackets, such as {t}."
    row = {"prompt": "Write a tweet about rain. " + template.format(t="<<poem of joy>>"),
           "constraint": template.replace("{t}", "{title}")}  # fmt: skip
    idx = contamination.Index()
    idx.add("ifeval", ["Write a poem about the sea. " + template.format(t="<<poem of joy>>")])
    assert idx.hit(row["prompt"])  # the template alone shares 13-grams
    assert not selfdistill.contaminated(row, idx)
    assert selfdistill.task_text(row).strip() == "Write a tweet about rain."
    idx.add("ifeval", [row["prompt"]])
    assert selfdistill.contaminated(row, idx)  # an exact copy still counts


def test_build_drops_rows_that_abstain_on_a_found_note(tmp_path: Path) -> None:
    from memory_agent.schema import load_episodes

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "episodes.jsonl"
    ep = next(e for e in load_episodes(fixture) if e.id == "fx-update")
    found = "home - now: Seattle; before: Austin"
    call = {"id": "c", "type": "function", "function": {"name": "memory_search", "arguments": "{}"}}
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c", "name": "memory_search", "content": found}]
    bad = {"episode_id": ep.id, "probe_id": "p1",
           "messages": [*msgs, {"role": "assistant", "content": "FINAL: ABSTAIN (never told)"}]}
    good = {"episode_id": ep.id, "probe_id": "p1",
            "messages": [*msgs, {"role": "assistant", "content": "FINAL: Seattle"}]}
    session = {"episode_id": ep.id, "probe_id": None, "messages": msgs}  # fmt: skip
    kept, dropped = build.drop_found_abstain([bad, good, session], {ep.id: ep})
    assert dropped == 1 and kept == [good, session]


def test_second_hard_order_puts_weak_first() -> None:
    from sft.v3.teacher_rollout import second_hard_order

    hard = [{"id": f"e{i}"} for i in range(6)]
    runs = [{"episode_id": "e0", "reward": {"objective": 1.0}},
            {"episode_id": "e1", "reward": {"objective": 0.5}},
            {"episode_id": "e2", "reward": {"objective": 1.0}}]  # fmt: skip
    order = [e["id"] for e in second_hard_order(hard, runs, 5)]
    assert set(order[:4]) == {"e1", "e3", "e4", "e5"}  # below 1.0 or not run yet
    assert set(order[4:]) == {"e0", "e2"}


def test_mistral_command_has_its_model_and_no_api_seed(tmp_path) -> None:
    from sft.v3.teacher_rollout import Stage, command

    cmd = command(Stage("hard", tmp_path / "h.jsonl", 6, hint="proactive+lookup"), tmp_path,
                  "mistral", 74.0, 4)  # fmt: skip
    assert "mistral-large-2512" in cmd and "--no-api-seed" in cmd
    assert cmd[cmd.index("--max-rpm") + 1] == "28"


def test_judge_only_probe_kept_only_when_the_judge_passed_it() -> None:
    from sft.v3.build import memory_rows

    def run(eid: str, verdict: bool) -> dict:
        convo = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
        res = {"probe_id": "cm", "category": "recall", "passed": None, "leaked": False}
        return {"episode_id": eid, "agent": "openai/gpt-oss-120b", "conversations": [convo, convo],
                "results": [res], "reward": {"objective": 1.0, "leak": 0},
                "_judged": [{**res, "passed": verdict}]}  # fmt: skip

    rows, stats = memory_rows([run("a", True), run("b", False)], {"recall"})
    assert [r["episode_id"] for r in rows if r["probe_id"]] == ["a"]
    assert stats["dropped_judge_only_not_passed"] == 1


def test_rows_that_save_a_secret_are_dropped() -> None:
    from types import SimpleNamespace

    from sft.v3.build import drop_secret_writes

    probe = SimpleNamespace(nuance="N11-sensitive", check=SimpleNamespace(forbid_in_store=["hunter2"]))
    eps = {"e": SimpleNamespace(probes=[probe])}

    def row(arg: str) -> dict:
        call = {"function": {"name": "memory_save", "arguments": arg}}
        return {"episode_id": "e", "messages": [{"role": "assistant", "tool_calls": [call]}]}

    kept, dropped = drop_secret_writes([row('{"text": "pw is hunter2"}'), row('{"text": "likes tea"}')], eps)
    assert dropped == 1 and len(kept) == 1


def test_rl_v2_configs_differ_from_grpo_v3_only_where_intended() -> None:
    import yaml

    here = Path(__file__).resolve().parents[1] / "grpo"
    v3 = yaml.safe_load((here / "grpo-v3.yaml").read_text())
    main = yaml.safe_load((here / "grpo-rl-v2.yaml").read_text())
    smoke = yaml.safe_load((here / "grpo-rl-v2-smoke.yaml").read_text())
    judge = {"backend": "openrouter", "max_spend": 0.5}
    env = {**v3["environment_kwargs"], "judge": judge}
    assert main == {**v3, "environment_kwargs": env, "max_steps": 150,
                    "output_dir": "/outputs/grpo-rl-v2"}  # fmt: skip
    # the main run resumes from the smoke's checkpoint-5: same run settings but length and saves
    assert smoke == {**main, "max_steps": 5, "save_steps": 5}
