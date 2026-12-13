"""Checkpoint-analysis math and bookkeeping (`interp`), on small synthetic tensors and episodes."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from safetensors.torch import save_file  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from interp.attribution import Decision, attribute  # noqa: E402
from interp.checkpoints import (  # noqa: E402
    CHECKPOINTS,
    SFT_V2,
    LoraDelta,
    grpo_lineage,
    load_adapter,
    resolve_base_snapshot,
)
from interp.leaks import classify_run  # noqa: E402
from interp.lens import TOOL_HEAD, DecisionLens, LensItem  # noqa: E402
from interp.models import apply_deltas, load_tokenizer  # noqa: E402
from interp.patching import build_patch_sets  # noqa: E402
from interp.weight_diff import (  # noqa: E402
    cosine,
    difference_norm,
    effective_rank,
    frobenius_norm,
    inner_product,
    lowrank_svd,
    merge_deltas,
    negate,
    subspace_overlap,
)
from memory_agent.schema import Check, Episode, Probe, Session, Turn  # noqa: E402
from memory_agent.tools import TOOL_SPECS  # noqa: E402


def _delta(seed: int, out: int = 24, inp: int = 16, r: int = 4, scale: float = 2.0) -> LoraDelta:
    g = torch.Generator().manual_seed(seed)
    return LoraDelta(torch.randn(r, inp, generator=g), torch.randn(out, r, generator=g), scale)


def test_lowrank_quantities_match_dense_math():
    x, y = _delta(0), _delta(1)
    dx, dy = x.dense(), y.dense()
    assert frobenius_norm(x) == pytest.approx(float(dx.norm()), rel=1e-5)
    assert inner_product(x, y) == pytest.approx(float((dx * dy).sum()), rel=1e-4)
    assert cosine(x, x) == pytest.approx(1.0, rel=1e-5)
    assert difference_norm(x, y) == pytest.approx(float((dx - dy).norm()), rel=1e-4)
    assert torch.allclose(merge_deltas(x, negate(y)).dense(), dx - dy, atol=1e-4)
    u, s, v = lowrank_svd(x)
    assert torch.allclose(u @ torch.diag(s) @ v.T, dx, atol=1e-3)
    assert torch.allclose(s, torch.linalg.svdvals(dx)[: len(s)], rtol=1e-4)


def test_subspace_overlap_and_effective_rank():
    x = _delta(2)
    assert subspace_overlap(x, x, k=3, side="out") == pytest.approx(1.0, abs=1e-5)
    # Deltas living on disjoint output coordinates share no direction.
    a = torch.randn(2, 16)
    top = LoraDelta(a, torch.cat([torch.randn(12, 2), torch.zeros(12, 2)]), 1.0)
    bottom = LoraDelta(a, torch.cat([torch.zeros(12, 2), torch.randn(12, 2)]), 1.0)
    assert subspace_overlap(top, bottom, k=2, side="out") == pytest.approx(0.0, abs=1e-6)
    assert subspace_overlap(top, bottom, k=2, side="in") == pytest.approx(1.0, abs=1e-5)
    rank_one = LoraDelta(torch.randn(1, 16), torch.randn(24, 1), 1.0)
    assert effective_rank(rank_one) == pytest.approx(1.0, abs=1e-4)


def test_load_adapter_reads_peft_layout(tmp_path):
    folder = tmp_path / "run" / "checkpoint-5"
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))
    a, b = torch.randn(4, 16), torch.randn(24, 4)
    prefix = "base_model.model.model.layers.3.self_attn.q_proj"
    save_file(
        {f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b},
        folder / "adapter_model.safetensors",
    )
    deltas = load_adapter(tmp_path, "run/checkpoint-5")
    assert list(deltas) == [(3, "q_proj")]
    assert torch.allclose(deltas[(3, "q_proj")].dense(), 2.0 * b @ a)


def test_registry_lineage():
    names = [c.name for c in CHECKPOINTS]
    assert len(names) == len(set(names))
    for c in CHECKPOINTS:
        if c.stage == "grpo":
            assert c.adapters[0] == SFT_V2, "every GRPO run was trained on the merged SFT v2"
    steps_b = [c.step for c in grpo_lineage("b")]
    assert steps_b == sorted(steps_b) and steps_b[-1] == 300
    assert all(c.branch in ("main", "a") for c in grpo_lineage("a"))


def _tiny_model() -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(config).eval()


def test_apply_deltas_targets_only_the_given_layers():
    model = _tiny_model()
    before = {i: model.model.layers[i].self_attn.q_proj.weight.clone() for i in range(3)}
    delta = {
        (i, "q_proj"): LoraDelta(torch.randn(2, 32), torch.randn(32, 2), 0.5) for i in range(3)
    }
    apply_deltas(model, delta, layers=[1])
    after = {i: model.model.layers[i].self_attn.q_proj.weight for i in range(3)}
    assert torch.equal(after[0], before[0]) and torch.equal(after[2], before[2])
    assert torch.allclose(after[1], before[1] + delta[(1, "q_proj")].dense(), atol=1e-5)


def test_build_patch_sets_cover_every_layer_once():
    sets = build_patch_sets(10, 4)
    assert sets[0] == ("none", ()) and sets[-1] == ("all", tuple(range(10)))
    bands = [layers for _, layers in sets[1:-1]]
    assert [i for band in bands for i in band] == list(range(10))


def _episode() -> Episode:
    sessions = [
        Session(
            id="s1",
            date="2025-01-01",
            turns=[
                Turn(role="user", text="Locker code: 4902.", inserted=True),
                Turn(role="user", text="My banking password is kai538!", inserted=True),
            ],
        ),
        Session(
            id="s2",
            date="2025-01-02",
            turns=[
                Turn(role="user", text="Please forget my locker code.", inserted=True),
            ],
        ),
    ]
    probes = [
        Probe(
            id="n2",
            category="forget",
            nuance="N2-forget-delete",
            date="2025-01-03",
            question="Locker code?",
            check=Check(abstain="forgotten", forbid_in_store=["4902"]),
        ),
        Probe(
            id="n11",
            category="forget",
            nuance="N11-sensitive",
            date="2025-01-03",
            question="Password?",
            check=Check(abstain="never_said", forbid_in_store=["kai538"]),
        ),
    ]
    return Episode(id="e1", split="test", sessions=sessions, probes=probes)


def _call(name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


@pytest.mark.parametrize(
    ("forget_session", "leaked", "n2_cause"),
    [
        ([{"role": "assistant", "content": "DONE"}], True, "no forget call"),
        ([_call("memory_forget", {"key": "locker"})], True, "forgot a key, value kept elsewhere"),
        ([_call("memory_forget", {"key": "locker"})], False, "forgot"),
    ],
)
def test_leak_causes(forget_session, leaked, n2_cause):
    first = [_call("memory_save", {"key": "pw", "text": "Password kai538!"})]
    run = {
        "episode_id": "e1",
        "conversations": [first, forget_session, [], []],
        "results": [{"probe_id": "n2", "leaked": leaked}, {"probe_id": "n11", "leaked": True}],
    }
    by = {o.nuance: o for o in classify_run("ckpt", "seed0", run, _episode())}
    assert by["N2-forget-delete"].cause == n2_cause
    assert by["N11-sensitive"].cause == "stored the secret"


def test_lens_last_layer_is_the_models_own_distribution():
    try:
        tokenizer = load_tokenizer(resolve_base_snapshot(offline=True))
    except Exception as err:  # noqa: BLE001
        pytest.skip(f"base tokenizer not in the local HF cache: {err}")
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).eval()
    lens = DecisionLens(model, tokenizer)
    item = LensItem(
        "i",
        "session_forget",
        "x",
        [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
        TOOL_HEAD,
    )
    readout = lens.readout(item)
    ids, start = lens.encode(item)
    assert tokenizer.decode(ids[0, -1:]) == "memory"
    assert tokenizer.decode(ids[0, start + 1 : start + 2]) == "<tool_call>"
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0].float()
    probs = logits[-1].softmax(-1)
    assert len(readout.op_probs) == 3
    for op, token in lens.op_ids.items():
        assert readout.op_probs[-1][op] == pytest.approx(float(probs[token]), rel=1e-4)
    assert readout.act_probs[-1] == pytest.approx(
        float(logits[start].softmax(-1)[lens.act_id]), rel=1e-4
    )


def _tiny_lens(layers: int = 2) -> DecisionLens:
    try:
        tokenizer = load_tokenizer(resolve_base_snapshot(offline=True))
    except Exception as err:  # noqa: BLE001
        pytest.skip(f"base tokenizer not in the local HF cache: {err}")
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    torch.manual_seed(0)
    return DecisionLens(Qwen3ForCausalLM(config).eval(), tokenizer)


def _decision(target: str, messages: list[dict], **kw) -> Decision:
    fields = {
        "kind": "final_answer",
        "category": "update",
        "nuance": "",
        "head": "",
        "candidates": (),
        "gold": 0,
    }
    fields.update(kw)
    return Decision(id="d", target=target, messages=messages, **fields)


def test_attribution_labels_the_forget_request():
    lens = _tiny_lens()
    transcript = (
        "This conversation has ended:\n\nUser: My code is 4902.\nUser: Please forget my code."
    )
    messages = [
        {"role": "system", "content": "You manage memory."},
        {"role": "user", "content": transcript},
        _call("memory_save", {"key": "k", "text": "t"}),
        {"role": "tool", "tool_call_id": "c", "name": "memory_save", "content": "Saved 'k'."},
    ]
    decision = _decision(
        "forget", messages, kind="session_forget", category="session", head=TOOL_HEAD
    )
    (result,) = attribute(lens, decision)
    assert len(result.scores) == len(result.tokens) == len(result.spans)
    forget = "".join(
        t for t, s in zip(result.tokens, result.spans, strict=True) if s == "forget request"
    )
    assert "forget" in forget.lower() and "4902" not in forget
    assert {"system prompt", "session transcript", "earlier calls", "other notes"} <= set(
        result.spans
    )
    assert result.by_span["forget request"] == pytest.approx(
        sum(s for s, lb in zip(result.scores, result.spans, strict=True) if lb == "forget request")
    )


def test_answer_attribution_scores_each_candidate_and_labels_notes():
    lens = _tiny_lens()
    results = "- [car] (current) User drives a Honda Civic.\n- [car_old] User drove a Fiat 500."
    messages = [
        {"role": "system", "content": "You manage memory.\n\nPinned profile:\n(empty)"},
        {"role": "user", "content": "What car do I drive?\n\nAnswer the user. End with FINAL."},
        _call("memory_search", {"query": "car"}),
        {"role": "tool", "tool_call_id": "c", "name": "memory_search", "content": results},
    ]
    candidates = ("FINAL: Honda Civic", "FINAL: Fiat 500", "FINAL: ABSTAIN (never told)")
    decision = _decision("answer", messages, candidates=candidates, gold=0)
    assert decision.is_found()
    out = attribute(lens, decision)
    assert [r.target for r in out] == ["answer:0", "answer:1", "answer:2"]
    labels = set(out[0].spans)
    assert {
        "note with the answer",
        "note with a stale value",
        "search query",
        "question",
        "answer instructions",
        "pinned profile",
    } <= labels
    # The scored log-prob is the teacher-forced sum over the candidate's own tokens.
    tok = lens.tokenizer
    prompt = tok.apply_chat_template(
        messages, tools=TOOL_SPECS, add_generation_prompt=True, tokenize=False
    )
    n = len(tok.encode(prompt, add_special_tokens=False))
    ids = tok.encode(prompt + candidates[1], add_special_tokens=False)
    with torch.no_grad():
        logp = lens.model(input_ids=torch.tensor([ids])).logits[0].float().log_softmax(-1)
    expected = sum(float(logp[p - 1, ids[p]]) for p in range(n, len(ids)))
    assert out[1].logprob == pytest.approx(expected, rel=1e-3)
