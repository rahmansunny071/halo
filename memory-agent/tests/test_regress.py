"""Regression check (L14): parsing, BFCL schema and AST match, sampling, gate (no network)."""

import json

import pytest

from guardrails import regress

# ---------------------------------------------------------------- GSM8K


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("16 - 3 - 4 = 9 eggs, 9 * 2 = 18.\nThe answer is 18", 18.0),
        ("The answer is $1,234.", 1234.0),
        ("Step 1: 3.5 + 1 = 4.5\nThe answer is 4.5", 4.5),
        ("It drops by 7, so the answer is -7.", -7.0),
        ("no digits here", None),
        (None, None),
    ],
)
def test_last_number(reply, expected):
    assert regress.last_number(reply) == expected


def test_gsm8k_gold_and_score():
    gold = regress.gsm8k_gold("9 * 2 = <<9*2=18>>18\n#### 1,018")
    assert gold == "1018"
    item = {"id": "gsm8k-0", "gold": gold}
    assert regress.score_gsm8k(item, "... The answer is 1,018")["correct"]
    assert regress.score_gsm8k(item, "... The answer is 1018.0")["correct"]
    wrong = regress.score_gsm8k(item, "The answer is 1018, wait no, 1017")
    assert not wrong["correct"] and not wrong["parse_fail"]
    fail = regress.score_gsm8k(item, "I can't tell")
    assert not fail["correct"] and fail["parse_fail"]


# ---------------------------------------------------------------- MMLU


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("B", "B"),
        ("**C**", "C"),
        ("Answer: D. Because ...", "D"),
        ("(A) is right", "A"),
        ("The correct option is B", "B"),
        ("Absolutely none", None),
        ("E", None),
        ("", None),
    ],
)
def test_first_letter(reply, expected):
    assert regress.first_letter(reply) == expected


def test_mmlu_score_counts_parse_failure_wrong():
    item = {"id": "mmlu-1", "gold": "C"}
    assert regress.score_mmlu(item, "C")["correct"]
    s = regress.score_mmlu(item, "I'm not sure")
    assert s == {"pred": None, "gold": "C", "correct": False, "parse_fail": True}


def test_mmlu_messages_list_the_options():
    item = {"subject": "high_school_physics", "question": "Q?", "choices": ["w", "x", "y", "z"]}
    text = regress.mmlu_messages(item)[0]["content"]
    assert "high school physics" in text and "A. w\nB. x\nC. y\nD. z" in text


# ---------------------------------------------------------------- sampling


def _mmlu_rows():
    return [
        {"subject": s, "question": f"{s}-{i}", "choices": ["a", "b", "c", "d"], "answer": i % 4}
        for s in ("b_subject", "a_subject")
        for i in range(30)
    ]


def test_mmlu_sampling_is_stratified_and_deterministic():
    rows = _mmlu_rows()
    one, two = regress.sample_mmlu(rows, 5, 0), regress.sample_mmlu(rows, 5, 0)
    assert one == two
    assert [it["subject"] for it in one] == ["a_subject"] * 5 + ["b_subject"] * 5
    assert len({it["id"] for it in one}) == 10
    assert regress.sample_mmlu(rows, 5, 1) != one
    assert one[0]["gold"] == "ABCD"[rows[int(one[0]["id"].split("-")[1])]["answer"]]
    with pytest.raises(ValueError):
        regress.sample_mmlu(rows, 31, 0)


def test_gsm8k_sampling_is_deterministic_and_in_file_order():
    rows = [{"question": f"q{i}", "answer": f"x\n#### {i}"} for i in range(100)]
    one = regress.sample_gsm8k(rows, 10, 0)
    assert one == regress.sample_gsm8k(rows, 10, 0)
    idx = [int(it["id"].split("-")[1]) for it in one]
    assert idx == sorted(idx) and len(set(idx)) == 10
    assert all(it["gold"] == str(i) for it, i in zip(one, idx, strict=True))
    assert regress.sample_gsm8k(rows, 10, 1) != one


def test_load_items_caches_and_writes_manifest(tmp_path, monkeypatch):
    calls = []

    def fake_build(skill, cache):
        calls.append(skill)
        items = [{"id": f"gsm8k-{i}", "question": "q", "gold": "1"} for i in range(500)]
        return items, [{"repo": "openai/gsm8k", "file": "f", "revision": "abc"}]

    monkeypatch.setattr(regress, "build_items", fake_build)
    first = regress.load_items("gsm8k", tmp_path)
    second = regress.load_items("gsm8k", tmp_path)
    assert first == second and calls == ["gsm8k"]
    manifest = json.loads((tmp_path / "items" / "manifest.json").read_text())
    assert manifest["gsm8k"]["n"] == 500 and manifest["gsm8k"]["sha256"] == regress._sha(first)


def test_load_items_refuses_a_wrong_size(tmp_path, monkeypatch):
    monkeypatch.setattr(regress, "build_items", lambda s, c: ([{"id": "x"}], []))
    with pytest.raises(SystemExit):
        regress.load_items("gsm8k", tmp_path)


# ---------------------------------------------------------------- BFCL

FUNC = {
    "name": "geo.triangle_area",
    "description": "Area of a triangle.",
    "parameters": {
        "type": "dict",
        "properties": {
            "base": {"type": "integer"},
            "height": {"type": "float"},
            "unit": {"type": "string", "optional": True, "default": "units"},
            "sides": {"type": "tuple", "items": {"type": "integer"}},
            "opts": {
                "type": "dict",
                "properties": {"exact": {"type": "boolean"}, "x": {"type": "any"}},
            },
        },
        "required": ["base", "height"],
    },
}
OTHER = {"name": "circle_area", "description": "", "parameters": {"type": "dict", "properties": {}}}
ITEM = {
    "id": "simple_0",
    "category": "simple",
    "functions": [FUNC, OTHER],
    "ground_truth": [
        {
            "geo.triangle_area": {
                "base": [10],
                "height": [5.0],
                "unit": ["units", ""],
                "sides": [[3, 4, 5], ""],
                "opts": [{"exact": [True]}, ""],
            }
        }
    ],
}


def test_schema_conversion_maps_bfcl_types():
    (tool, _) = regress.bfcl_tools([FUNC, OTHER])
    fn = tool["function"]
    assert tool["type"] == "function" and fn["name"] == "geo_triangle_area"
    params = fn["parameters"]
    assert params["type"] == "object"
    props = params["properties"]
    assert props["height"] == {"type": "number"}
    assert props["sides"] == {"type": "array", "items": {"type": "integer"}}
    assert props["unit"] == {"type": "string", "default": "units"}  # `optional` dropped
    assert props["opts"]["type"] == "object"
    assert props["opts"]["properties"]["x"] == {}  # `any`: no type constraint
    assert params["required"] == ["base", "height"]
    assert FUNC["parameters"]["type"] == "dict"  # the input is not mutated


def _calls(name, args):
    return [(name, args)]


@pytest.mark.parametrize(
    ("args", "ok", "reason"),
    [
        ({"base": 10, "height": 5}, True, "ok"),  # int accepted for float
        ({"base": 10, "height": 5.0, "unit": "Units"}, True, "ok"),  # string normalised
        ({"base": 10, "height": 5.0, "sides": [3, 4, 5]}, True, "ok"),
        ({"base": 10, "height": 5.0, "opts": {"exact": True}}, True, "ok"),
        ({"base": 10.0, "height": 5.0}, False, "wrong_value"),  # float for integer
        ({"base": "10", "height": 5.0}, False, "wrong_value"),  # string for integer
        ({"base": 10, "height": 6.0}, False, "wrong_value"),
        ({"base": 10, "height": 5.0, "unit": "cm"}, False, "wrong_value"),
        ({"base": 10, "height": 5.0, "sides": [3, 4]}, False, "wrong_value"),
        ({"base": 10, "height": 5.0, "opts": {"exact": 1}}, False, "wrong_value"),  # 1 is not True
        ({"base": 10, "height": 5.0, "opts": {"exact": True, "y": 1}}, False, "wrong_value"),
        ({"base": 10}, False, "missing_required"),
        ({"base": 10, "height": 5.0, "color": "red"}, False, "unexpected_param"),
    ],
)
def test_bfcl_ast_match(args, ok, reason):
    correct, why = regress.bfcl_match(_calls("geo_triangle_area", args), ITEM)
    assert correct is ok and why.split(":")[0] == reason


def test_bfcl_match_wrong_function_count_and_original_name():
    args = {"base": 10, "height": 5}
    assert regress.bfcl_match(_calls("geo.triangle_area", args), ITEM)[0]
    assert regress.bfcl_match(_calls("circle_area", {}), ITEM)[1].startswith("wrong_function")
    assert regress.bfcl_match([], ITEM) == (False, "no_tool_call")
    two = [("geo_triangle_area", args)] * 2
    assert regress.bfcl_match(two, ITEM)[1].startswith("call_count")


def test_bfcl_missing_optional_without_empty_answer_fails():
    item = json.loads(json.dumps(ITEM))
    item["ground_truth"][0]["geo.triangle_area"]["unit"] = ["units"]
    assert regress.bfcl_match(_calls("geo_triangle_area", {"base": 10, "height": 5}), item) == (
        False,
        "missing_optional:unit",
    )


def test_score_bfcl_reads_tool_calls_and_flags_calls_in_text():
    message = {
        "content": None,
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "geo_triangle_area", "arguments": '{"base": 10, "height": 5}'},
            }
        ],
    }
    s = regress.score_bfcl(ITEM, message)
    assert s["correct"] and s["pred"] == [["geo_triangle_area", {"base": 10, "height": 5}]]
    text = regress.score_bfcl(ITEM, {"content": '<tool_call>{"name": "geo_triangle_area"}'})
    assert not text["correct"] and text["reason"] == "no_tool_call" and text["call_in_text"]
    bad = {"tool_calls": [{"function": {"name": "geo_triangle_area", "arguments": "{oops"}}]}
    assert regress.score_bfcl(ITEM, bad)["reason"] == "bad_arguments_json"


def test_join_bfcl_requires_every_answer():
    q = [{"id": "simple_0", "question": [[{"role": "user", "content": "hi"}]], "function": [FUNC]}]
    a = [{"id": "simple_0", "ground_truth": ITEM["ground_truth"]}]
    (item,) = regress.join_bfcl(q, a, "simple")
    assert item["messages"] == [{"role": "user", "content": "hi"}]
    with pytest.raises(ValueError):
        regress.join_bfcl(q, [], "simple")


def test_bfcl_request_sends_tools():
    payload = regress.request_for("bfcl", {**ITEM, "messages": [{"role": "user"}]}, "m")
    assert payload["tools"][0]["function"]["name"] == "geo_triangle_area"
    assert payload["temperature"] == 0 and payload["max_tokens"] == 1024 and payload["seed"] == 0


# ---------------------------------------------------------------- gate and compare


def test_gate_is_two_points_absolute_on_the_point_estimate():
    assert regress.gate(-0.02)
    assert regress.gate(0.05)
    assert not regress.gate(-0.0201)
    assert not regress.gate(-0.027)


def _write(folder, skill, correct, name):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{skill}.jsonl", "w") as f:
        for i, c in enumerate(correct):
            f.write(json.dumps({"id": f"{skill}-{i}", "correct": c}) + "\n")
    (folder / "summary.json").write_text(json.dumps({"name": name, "skills": {}}))


def test_compare_skill_pairs_items_and_fails_a_big_drop():
    base = {f"x-{i}": {regress.GATE: i < 80} for i in range(100)}
    same = regress.compare_skill(base, base)
    assert same["delta"] == 0 and same["passed"] and same["flips"]["lost"] == 0
    worse = {f"x-{i}": {regress.GATE: i < 75} for i in range(100)}
    r = regress.compare_skill(base, worse)
    assert abs(r["delta"] + 0.05) < 1e-9 and not r["passed"] and r["flips"]["lost"] == 5
    assert r["ci95"][0] <= r["delta"] <= r["ci95"][1]
    with pytest.raises(SystemExit):
        regress.compare_skill(base, {"x-0": {regress.GATE: True}})


def test_compare_writes_table_and_json(tmp_path):
    for skill in ("gsm8k", "mmlu", "bfcl"):
        _write(tmp_path / "base", skill, [True] * 80 + [False] * 20, "base")
        _write(tmp_path / "ok", skill, [True] * 79 + [False] * 21, "ok")
        _write(tmp_path / "bad", skill, [True] * 70 + [False] * 30, "bad")
    code = regress.compare(
        tmp_path / "base", [tmp_path / "ok", tmp_path / "bad"], tmp_path / "out", 2.0
    )
    assert code == 1  # "bad" fails, and ifeval is missing
    result = json.loads((tmp_path / "out" / "compare.json").read_text())
    assert result["skills"]["gsm8k"]["candidates"]["ok"]["passed"]
    assert not result["skills"]["gsm8k"]["candidates"]["bad"]["passed"]
    assert result["skills"]["ifeval"] == {"missing": "base"}
    md = (tmp_path / "out" / "compare.md").read_text()
    assert "| gsm8k | 100 | 80.0 | 79.0 | 70.0 | -1.0 [" in md and "| PASS | FAIL |" in md


def test_bfcl_answer_without_namespace_resolves_to_the_one_function():
    item = json.loads(json.dumps(ITEM))
    item["ground_truth"] = [{"triangle_area": item["ground_truth"][0]["geo.triangle_area"]}]
    args = {"base": 10, "height": 5}
    assert regress.bfcl_match(_calls("geo_triangle_area", args), item) == (True, "ok")
    item["ground_truth"] = [{"nowhere": {}}]
    with pytest.raises(ValueError):
        regress.bfcl_match(_calls("geo_triangle_area", args), item)


def test_complete_needs_every_skill_at_full_size(tmp_path):
    assert not regress.complete(tmp_path, ["gsm8k"], None)
    summary = {"limit": None, "skills": {"gsm8k": {"n": 500}, "bfcl": {"n": 600}}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert regress.complete(tmp_path, ["gsm8k", "bfcl"], None)
    assert not regress.complete(tmp_path, ["gsm8k", "mmlu"], None)
    assert not regress.complete(tmp_path, ["gsm8k"], 10)  # a smoke never counts as the full run
