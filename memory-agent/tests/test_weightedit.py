"""Weight-editing lane (L10): decision items, proxy aggregation, the gate and edit specs.

Pure Python and numpy; the MLX scorer is covered by `test_weightedit_mlx.py`, which runs only
where MLX imports (Apple silicon).
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from memory_agent.schema import Check, Episode, Probe, Session, Turn
from memory_agent.tools import TOOL_NAMES
from memory_agent.weightedit.edits import (
    N_LAYERS,
    DeltaTerm,
    EditSpec,
    lora_factors,
    parse_lora_key,
    scan_specs,
)
from memory_agent.weightedit.items import (
    TOOL_HEAD,
    build_items,
    episode_in_split,
    forget_sessions,
    render_partial_calls,
    session_slots,
)
from memory_agent.weightedit.proxy import ItemScore, bootstrap_diff, gate, softmax_gold, summarize
from memory_agent.weightedit.search import (
    mutate,
    passes_guardrails,
    propose_group_scales,
    should_stop,
)


def _session(i: int, *user_lines: str) -> Session:
    return Session(
        id=f"s{i}", date=f"2025-01-0{i + 1}", turns=[Turn(role="user", text=t) for t in user_lines]
    )


def _episode() -> Episode:
    return Episode(
        id="ep1",
        split="test",
        sessions=[
            _session(0, "My gym locker code is 4902.", "I like tea."),
            _session(1, "Actually, please forget my gym locker code."),
            _session(2, "I moved to Denver."),
        ],
        probes=[
            Probe(
                id="n2",
                category="forget",
                nuance="N2",
                date="2025-02-01",
                question="What's my gym locker code?",
                check=Check(abstain="forgotten", forbid_in_store=["4902"]),
            ),
            Probe(
                id="r1",
                category="recall",
                nuance="R1",
                date="2025-02-01",
                question="Where do I live?",
                check=Check(must_include=[["Denver"]], must_exclude=["Boston"]),
            ),
            Probe(
                id="cm",
                category="recall",
                nuance="CM",
                date="2025-02-01",
                question="Anything?",
                check=Check(judge_only=True),
            ),
        ],
    )


def _call(name: str, args: dict) -> dict:
    return {
        "id": "c",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _conversations() -> list[list[dict]]:
    sys_user = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}]
    session = sys_user + [
        {"role": "assistant", "content": "", "tool_calls": [_call("memory_save", {"key": "k"})]},
        {"role": "tool", "tool_call_id": "c", "name": "memory_save", "content": "ok"},
        {"role": "assistant", "content": "", "tool_calls": [_call("memory_forget", {"key": "k"})]},
        {"role": "tool", "tool_call_id": "c", "name": "memory_forget", "content": "ok"},
        {"role": "assistant", "content": "DONE"},
    ]
    probe = sys_user + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("memory_search", {"query": "q"})],
        },
        {"role": "tool", "tool_call_id": "c", "name": "memory_search", "content": "hits"},
        {"role": "assistant", "content": "It is 4902.\nFINAL: 4902"},
    ]
    return [session, session, session, probe, probe, probe]


def test_forget_session_found_when_the_value_came_in_an_earlier_session():
    ep = _episode()
    assert forget_sessions(ep.sessions, ["4902"]) == [1]
    assert forget_sessions(ep.sessions, ["nowhere"]) == []


def test_render_partial_calls_matches_qwen_template_layout():
    calls = [_call("memory_save", {"key": "a"})]
    assert render_partial_calls("", []) == TOOL_HEAD
    assert render_partial_calls("note", []) == "note\n" + TOOL_HEAD
    assert render_partial_calls("", calls) == (
        '<tool_call>\n{"name": "memory_save", "arguments": {"key": "a"}}\n</tool_call>\n'
        + TOOL_HEAD
    )


def test_session_slots_one_per_assistant_turn_with_its_prefix():
    conv = _conversations()[0]
    slots = session_slots(conv)
    assert [len(prefix) for prefix, _ in slots] == [2, 4, 6]
    assert all(head.endswith(TOOL_HEAD) for _, head in slots)


def test_build_items_kinds_golds_and_skips():
    items = build_items(_episode(), "src", _conversations(), random.Random(0))
    kinds = {i.kind for i in items}
    assert kinds == {"probe_search", "session_forget", "session_noforget", "final_answer"}
    search = [i for i in items if i.kind == "probe_search"]
    assert len(search) == 3 and all(i.act for i in search)
    assert all(i.candidates[i.gold] == 'memory_search"' for i in search)
    forget = [i for i in items if i.kind == "session_forget"]
    assert {i.group for i in forget} == {"src:ep1:s1:session_forget"}
    assert all(i.candidates[i.gold] == 'memory_forget"' for i in forget)
    noforget = [i for i in items if i.kind == "session_noforget"]
    assert {i.group.split(":")[2] for i in noforget} <= {"s0", "s2"}  # never the forget session
    finals = {i.category: i for i in items if i.kind == "final_answer"}
    assert set(finals) == {"forget", "recall"}  # the judge-only probe has no code gold
    f = finals["forget"]
    assert f.candidates[f.gold] == "FINAL: ABSTAIN (asked to forget)"
    assert "FINAL: 4902" in f.candidates  # the leak is a foil
    r = finals["recall"]
    assert r.candidates == ["FINAL: Denver", "FINAL: Boston", "FINAL: ABSTAIN (never told)"]
    assert r.messages[-1]["role"] == "tool"  # the prefix stops before the saved answer


def test_build_items_rejects_mismatched_trajectories():
    with pytest.raises(ValueError, match="different data versions"):
        build_items(_episode(), "src", _conversations()[:4], random.Random(0))


def test_split_halves_are_disjoint_and_cover():
    ids = [f"ep{i}" for i in range(200)]
    search = {i for i in ids if episode_in_split(i, "search")}
    holdout = {i for i in ids if episode_in_split(i, "holdout")}
    assert search.isdisjoint(holdout) and search | holdout == set(ids)
    assert 60 < len(search) < 140


def _score(
    kind: str, p: float, group: str, ep: str = "e", p_tool: float | None = None
) -> ItemScore:
    return ItemScore(
        item_id=group,
        group=group,
        episode_id=ep,
        source="s",
        kind=kind,
        category="recall",
        p_gold=p,
        p_tool=p_tool,
    )


def test_softmax_gold():
    assert softmax_gold([0.0, 0.0], 0) == pytest.approx(0.5)
    assert softmax_gold([-1000.0, 0.0], 0) == pytest.approx(0.0)


def test_group_reduction_and_macro_mean():
    scores = [
        _score("session_forget", 0.1, "g1"),
        _score("session_forget", 0.9, "g1"),  # best slot
        _score("session_noforget", 0.0, "g2"),
        _score("session_noforget", 0.4, "g2"),  # worst
        _score("probe_search", 0.5, "g3", p_tool=0.5),
    ]
    s = summarize(scores)
    assert s["kinds"]["session_forget"] == pytest.approx(0.9)
    assert s["kinds"]["session_noforget"] == pytest.approx(0.6)  # 1 - 0.4
    assert s["kinds"]["probe_search"] == pytest.approx(0.25)
    assert s["proxy"] == pytest.approx((0.9 + 0.6 + 0.25) / 3)


def _model(level: float, n: int = 30) -> list[ItemScore]:
    return [_score("final_answer", level + 0.01 * (i % 3), f"g{i}", ep=f"e{i}") for i in range(n)]


def test_gate_passes_only_on_separated_order():
    good = gate([("base", _model(0.2)), ("sft", _model(0.5)), ("rl", _model(0.7))], n=200)
    assert good["passed"] and good["order"] == ["base", "sft", "rl"]
    bad = gate([("base", _model(0.2)), ("sft", _model(0.7)), ("rl", _model(0.5))], n=200)
    assert not bad["passed"]
    assert bad["steps"][1]["diff"] == pytest.approx(-0.2)


def test_bootstrap_needs_shared_episodes():
    a = [_score("final_answer", 0.1, "g", ep="x")]
    b = [_score("final_answer", 0.1, "g", ep="y")]
    with pytest.raises(ValueError, match="share no episode"):
        bootstrap_diff(a, b, n=10)


def test_parse_lora_key_and_factors():
    assert parse_lora_key("base_model.model.model.layers.12.self_attn.q_proj.lora_A.weight") == (
        12,
        "self_attn.q_proj",
        "A",
    )
    assert parse_lora_key("lm_head.weight") is None
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(4, 8)), rng.normal(size=(6, 4))
    tensors = {"x.layers.3.mlp.up_proj.lora_A.weight": a, "x.layers.3.mlp.up_proj.lora_B.weight": b}
    ((scaled_b, got_a),) = lora_factors(tensors, alpha=8, r=4).values()
    np.testing.assert_allclose(scaled_b @ got_a, 2.0 * b @ a)  # PEFT: W += (alpha / r) B A
    with pytest.raises(ValueError, match="only lora_A"):
        lora_factors({"x.layers.3.mlp.up_proj.lora_A.weight": a}, alpha=8, r=4)


def test_spec_validation_and_round_trip():
    spec = EditSpec("x", [DeltaTerm("sft-v2"), DeltaTerm("grpo-b-300", [1.5] * N_LAYERS)])
    assert EditSpec.from_dict(json.loads(spec.to_json())) == spec
    assert spec.deltas[1].layer_scale(7) == 1.5
    with pytest.raises(ValueError, match="unknown adapter"):
        EditSpec.from_dict({"name": "y", "deltas": [{"adapter": "nope"}]})
    with pytest.raises(ValueError, match="per-layer scales"):
        EditSpec.from_dict({"name": "y", "deltas": [{"adapter": "sft-v2", "scale": [1.0, 2.0]}]})


def test_expo_scan_specs():
    specs = scan_specs([0.0, 1.5])
    assert [s.deltas[1].scale for s in specs] == [0.0, 1.5]
    assert all(s.deltas[0] == DeltaTerm("sft-v2", 1.0) for s in specs)


def test_group_scales_expand_to_layers_and_mutation_is_seeded():
    scales = propose_group_scales([1.0, 2.0, 3.0])
    assert len(scales) == N_LAYERS and scales[0] == 1.0 and scales[-1] == 3.0
    spec = EditSpec("p", [DeltaTerm("sft-v2"), DeltaTerm("grpo-b-300", 1.5)])
    one = mutate(spec, groups=3, sigma=0.3, rng=random.Random(4), name="c")
    two = mutate(spec, groups=3, sigma=0.3, rng=random.Random(4), name="c")
    assert one == two
    grpo = one.deltas[1].scale
    assert isinstance(grpo, list) and len(grpo) == N_LAYERS and len(set(grpo)) <= 3
    assert one.deltas[0] == DeltaTerm("sft-v2")  # the SFT term is not searched
    assert TOOL_NAMES  # tools exist for the candidates


def test_guardrails_block_forget_everything_and_worse_answers():
    ref = {"session_noforget": 0.88, "final_answer": 0.45}
    assert passes_guardrails({"session_noforget": 0.86, "final_answer": 0.45}, ref, 0.03, 0.01)
    assert not passes_guardrails({"session_noforget": 0.80, "final_answer": 0.45}, ref, 0.03, 0.01)
    assert not passes_guardrails({"session_noforget": 0.88, "final_answer": 0.43}, ref, 0.03, 0.01)


def test_early_stop_after_patience_rounds_without_gain():
    assert not should_stop([0.70, 0.71], patience=2, min_gain=0.003)
    assert not should_stop([0.70, 0.71, 0.72], patience=2, min_gain=0.003)
    assert should_stop([0.70, 0.701, 0.702], patience=2, min_gain=0.003)
