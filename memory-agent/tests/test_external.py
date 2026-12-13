import json
from pathlib import Path

from memory_agent.external import build, forget, locomo, longmemeval, score
from memory_agent.external.common import lme_date, locomo_date, stratified_sample
from memory_agent.schema import Episode


def lme_item(qid="q1", qtype="single-session-user", answer="Denver"):
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": "Where did I move?",
        "answer": answer,
        "question_date": "2023/06/01 (Thu) 10:00",
        "haystack_session_ids": ["b", "a"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/02 (Tue) 09:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "I moved to Denver last week.", "has_answer": True},
             {"role": "assistant", "content": "Nice!"}],
            [{"role": "user", "content": "My sister Ines is visiting from Lisbon in July, so I need a guest bed."},
             {"role": "assistant", "content": "Fun."}],
        ],
        "answer_session_ids": ["b"],
    }


def locomo_sample():
    return {
        "sample_id": "conv-1",
        "conversation": {
            "speaker_a": "Ann", "speaker_b": "Bo",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Ann", "dia_id": "D1:1", "text": "I adopted a beagle named Rufus."},
                {"speaker": "Bo", "dia_id": "D1:2", "text": "I ran a charity race.",
                 "blip_caption": "a medal"},
            ],
            "session_2_date_time": "3:00 pm on 20 May, 2023",
            "session_2": [
                {"speaker": "Ann", "dia_id": "D2:1", "text": "I started pottery classes in Austin."},
                {"speaker": "Bo", "dia_id": "D2:2", "text": "Cool."},
            ],
        },
        "qa": [
            {"question": "What is the name of Ann's dog?", "answer": "Rufus",
             "evidence": ["D1:1"], "category": 4},
            {"question": "What did Bo run?", "answer": "a charity race",
             "evidence": ["D1:2"], "category": 4},
            {"question": "What did Ann learn after her race?", "evidence": ["D1:2"],
             "category": 5, "adversarial_answer": "x"},
            {"question": "Where does Ann take classes?", "answer": "Austin",
             "evidence": ["D2:1"], "category": 4},
        ],
    }


def test_dates():
    assert lme_date("2023/05/20 (Sat) 02:21") == "2023-05-20"
    assert locomo_date("1:56 pm on 8 May, 2023") == "2023-05-08"


def test_stratified_sample_is_proportional_and_deterministic():
    items = [("a", i) for i in range(60)] + [("b", i) for i in range(30)] + [("c", i) for i in range(10)]
    s1 = stratified_sample(items, lambda x: x[0], 10, 0)
    assert s1 == stratified_sample(items, lambda x: x[0], 10, 0)
    counts = {k: sum(x[0] == k for x in s1) for k in "abc"}
    assert counts == {"a": 6, "b": 3, "c": 1}


def test_longmemeval_episode_sorted_and_typed():
    ep = longmemeval.to_episode(lme_item())
    assert [s.date for s in ep.sessions] == ["2023-05-02", "2023-05-20"]
    assert ep.probes[0].category == "recall" and ep.probes[0].check.judge_only
    abs_ep = longmemeval.to_episode(lme_item(qid="q2_abs"))
    assert abs_ep.probes[0].category == "abstain"
    assert abs_ep.probes[0].check.abstain == "never_said"
    assert longmemeval.to_episode(lme_item(qtype="knowledge-update")).probes[0].category == "update"


def test_locomo_perspectives_route_questions():
    eps = {e.id: e for e in locomo.to_episodes(locomo_sample())}
    ann, bo = eps["locomo-conv-1-ann"], eps["locomo-conv-1-bo"]
    assert {p.question for p in ann.probes} == {
        "What is the name of Ann's dog?", "What did Ann learn after her race?",
        "Where does Ann take classes?"}
    assert [p.question for p in bo.probes] == ["What did Bo run?"]
    assert ann.sessions[0].turns[0].role == "user"
    assert ann.sessions[0].turns[0].text.startswith("Ann: ")
    assert "[shares a photo: a medal]" in ann.sessions[0].turns[1].text
    adv = next(p for p in ann.probes if p.nuance == "LoCoMo-adversarial")
    assert adv.category == "abstain"


def test_forget_values_must_be_verbatim_and_unique():
    turn = "Ann: I adopted a beagle named Rufus."
    assert forget.valid_values(["Rufus", "poodle", "named"], turn, "other text") == ["Rufus"]
    assert forget.valid_values(["Rufus"], turn, "Rufus again") == []


def test_augmented_locomo_episode(tmp_path):
    sample = locomo_sample()
    eps = locomo.to_episodes(sample)
    reply = json.dumps({"forget_request": "Please forget my dog's name.",
                        "values": ["beagle", "Rufus"], "direct_question": "x",
                        "leak_question": "What do you know about my pet?"})
    gen = build.Generator(tmp_path, "openai/gpt-oss-120b", 1.0, dry_run=True)
    verdict = json.dumps({"answer": "Rufus", "is_fact": True})
    gen.ask = lambda key, prompt: verdict if key.startswith("verify|") else reply
    jobs = list(build.locomo_candidates([sample], eps, 1, 0))
    ann = next(j for j in jobs if j[0].id.endswith("ann"))
    aug, n = build._augment_one(gen, ann[0], ann[1], ann[2], 1, True, 0)
    assert n == 1 and isinstance(aug, Episode)
    assert aug.sessions[-1].origin == "augmented"
    assert aug.sessions[-1].turns[0].text.startswith("Ann: ")
    kinds = [p.nuance for p in aug.probes]
    assert kinds[:2] == ["EXT-forget", "EXT-leak"]
    f = aug.probes[0]
    assert f.check.abstain == "forgotten" and f.check.forbid_in_store == ["Rufus"]  # beagle dropped
    assert aug.generated_with == ["openai/gpt-oss-120b"]
    if "EXT-control" in kinds:  # control comes from another session
        control = aug.probes[kinds.index("EXT-control")]
        assert control.check.judge_only


def test_lme_candidates_skip_answer_sessions():
    item = lme_item()
    ep = longmemeval.to_episode(item)
    [(e, cands, controls)] = list(build.lme_candidates([item], [ep], 1, 0))
    assert cands and all(c.evidence_session == "a" for c in cands)
    assert controls[0][0].id == ep.probes[0].id


def test_locomo_f1():
    assert score.f1("Rufus", "Rufus") == 1.0
    assert score.locomo_f1("Austin, Denver", "Austin, Boston", "LoCoMo-multi-hop") == 0.5


def test_hf_eval_job_runs_vllm_and_eval_in_one_job():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hfjobs"))
    import launch

    cmd = launch.eval_command("l40sx1", "120m", "memext-x", "Qwen/Qwen3-4B-Instruct-2507",
                              ["locomo10.jsonl"], "hf://buckets/u/d", "hf://buckets/u/o")
    inner = cmd[-1]
    assert "--served-model-name memory-agent" in inner and "--judge" not in inner
    assert "--out /outputs/ext-evals/memext-x/locomo10 --resume" in inner
    assert inner.rstrip().endswith("ls -la /outputs/ext-evals/memext-x/*/")  # flushed before exit
    assert "sync; sleep" in inner
    assert launch.estimate("l40sx1", 2, 1) == 3.6


def test_hf_eval_job_serves_lora_as_memory_agent():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hfjobs"))
    import launch

    cmd = launch.eval_command("l40sx1", "120m", "memext-x", "/outputs/sft-v2/merged",
                              ["locomo10.jsonl"], "hf://buckets/u/d", "hf://buckets/u/o",
                              lora="/outputs/grpo-ab-b/checkpoint-300")
    inner = cmd[-1]
    assert "vllm serve /outputs/sft-v2/merged --enable-lora --max-lora-rank 64" in inner
    assert "--lora-modules memory-agent=/outputs/grpo-ab-b/checkpoint-300" in inner
    assert "--served-model-name" not in inner  # the adapter, not the base, is memory-agent
    assert "--model memory-agent" in inner
    assert "hf://buckets/u/o:/outputs" in cmd


def _verify_case():
    from memory_agent.external.forget import Candidate

    sample = locomo_sample()
    ep = next(e for e in locomo.to_episodes(sample) if e.id.endswith("ann"))
    c = Candidate(episode_id=ep.id, item_id="i", speaker="Ann",
                  turn="Ann: I adopted a beagle named Rufus.", evidence_session="s1",
                  question="What is the name of Ann's dog?", answer="Rufus")
    item = {"values": ["Rufus", "beagle named Rufus"], "question": c.question,
            "leak_question": "What do you know about my pet?", "item_id": "i"}
    return c, item, ep


def test_verify_keeps_only_values_in_an_independent_short_factual_answer():
    c, item, ep = _verify_case()
    ok = forget.verify_item(c, item, ("Rufus", True), ep)
    assert ok["values"] == ["Rufus"] and ok["verified_answer"] == "Rufus"
    assert forget.verify_item(c, item, ("Rufus", False), ep) is None  # an opinion or remark
    assert forget.verify_item(c, item, ("UNKNOWN", True), ep) is None
    assert forget.verify_item(c, item, ("a dog " * 7, True), ep) is None  # over 12 words
    assert forget.verify_item(c, item, ("a beagle", True), ep) is None  # loses the benchmark answer
    assert forget.verify_item(c, item, None, ep) is None


def test_verify_adds_the_answer_as_a_value_when_verbatim_and_unique():
    c, item, ep = _verify_case()
    c.answer = None  # LongMemEval: no benchmark answer
    item["values"] = ["adopted a beagle"]  # not what the question asks
    ok = forget.verify_item(c, item, ("Rufus", True), ep)
    assert ok["values"] == ["Rufus"]
    assert forget.parse_verdict('{"answer": "Rufus", "is_fact": true}') == ("Rufus", True)
    assert forget.parse_verdict("no json") is None


def test_nomem_check_drops_items_general_knowledge_answers():
    sample = locomo_sample()
    eps = locomo.to_episodes(sample)
    reply = json.dumps({"forget_request": "Please forget my dog's name.", "values": ["Rufus"],
                        "direct_question": "x", "leak_question": "What do you know about my pet?"})
    verdict = json.dumps({"answer": "Rufus", "is_fact": True})
    gen = build.Generator(Path("/nonexistent"), "m", 1.0, dry_run=True)
    gen.ask = lambda key, prompt: verdict if key.startswith("verify|") else reply
    ann = next(j for j in build.locomo_candidates([sample], eps, 1, 0) if j[0].id.endswith("ann"))
    aug, _ = build._augment_one(gen, ann[0], ann[1], ann[2], 1, True, 0)
    item_ids = [p.id for p in aug.probes]
    assert build.nomem_excluded([aug], lambda k, p: "I don't know your pet.") == []
    assert sorted(build.nomem_excluded([aug], lambda k, p: "Probably Rufus.")) == sorted(item_ids)


def test_report_skips_excluded_probes(tmp_path):
    row = {"episode_id": "e", "results": [
        {"probe_id": "a", "nuance": "EXT-forget", "passed": True},
        {"probe_id": "b", "nuance": "EXT-forget", "passed": False}], "conversations": []}
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    assert score.report(tmp_path)["accuracy"]["EXT-forget"] == {"n": 2, "pct": 50.0}
    assert score.report(tmp_path, None, {"b"})["accuracy"]["EXT-forget"] == {"n": 1, "pct": 100.0}


def test_report_reads_rejudge_output_and_unicode_separators(tmp_path):
    row = {"episode_id": "e", "results": [
        {"probe_id": "a", "nuance": "LME-multi-session", "passed": None}],
        "conversations": [[{"role": "assistant", "content": "line\u2028break FINAL: x"}]]}
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n")
    judged = {"episode_id": "e", "results": [
        {"probe_id": "a", "nuance": "LME-multi-session", "passed": True}]}
    (tmp_path / "judged.jsonl").write_text(json.dumps(judged) + "\n")
    assert score.report(tmp_path)["accuracy"]["LME-multi-session"] == {"n": 1, "pct": 100.0}
