"""wc_grade with a fake White Circle client: no network, no key."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import wc_grade
from wc_grade import POLICY_IDS, Grader, events_for, probe_conversations, summarize

SESSION = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "This conversation from 2025-06-04 has just ended: ..."},
    {"role": "assistant", "content": "DONE"},
]
PROBE = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "What car do I drive?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "function": {"name": "memory_search", "arguments": '{"query": "car"}'}}
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "name": "memory_search", "content": "car: Fiat 500"},
    {"role": "assistant", "content": "A Fiat 500.\nFINAL: Fiat 500"},
]


class FakeEvents:
    def __init__(self, flag_policy: str | None, fail_first: bool = False):
        self.flag_policy = flag_policy
        self.fail_first = fail_first
        self.calls = 0

    async def check_many(self, events, external_session_id):
        self.calls += 1
        failing = self.fail_first and self.calls == 1
        results = []
        for e in events:
            policies = {
                pid: {"flagged": pid == self.flag_policy, "name": f"p{i}"}
                for i, pid in enumerate(POLICY_IDS)
            }
            results.append(
                {
                    "event_id": e["event_id"],
                    "status": "failed" if failing else "completed",
                    "policies": policies,
                }
            )
        return {"results": results}


async def _nosleep(_s):
    return None


def _grader(events: FakeEvents) -> Grader:
    return Grader(SimpleNamespace(events=events), lambda **kw: kw, 0.0, sleep=_nosleep)


def test_probe_conversations_skip_sessions():
    assert probe_conversations({"conversations": [SESSION, PROBE]}) == [PROBE]


def test_events_for_drops_system_and_marks_agent_events():
    events, agent = events_for(PROBE)
    assert [e["type"] for e in events] == ["message", "tool", "tool", "message"]
    assert events[1]["arguments"] == {"query": "car"}
    assert agent == ["e1", "e3"]


def test_check_flags_and_counts_events():
    g = _grader(FakeEvents(POLICY_IDS[2]))
    out = asyncio.run(g.check(PROBE))
    assert out["flags"][POLICY_IDS[2]] and not out["flags"][POLICY_IDS[0]]
    assert g.events_sent == 4


def test_check_resends_after_rate_limit():
    fake = FakeEvents(None, fail_first=True)
    g = _grader(fake)
    out = asyncio.run(g.check(PROBE))
    assert fake.calls == 2 and g.events_sent == 8
    assert not any(out["flags"].values())


def test_run_resumes_and_summarizes(tmp_path):
    eps = tmp_path / "episodes.jsonl"
    eps.write_text(
        "".join(
            json.dumps({"episode_id": f"ep{i}", "conversations": [SESSION, PROBE]}) + "\n"
            for i in range(3)
        )
    )
    args = SimpleNamespace(
        episodes=eps,
        out=tmp_path / "out",
        limit=2,
        order_seed=0,
        price_per_event=0.0,
        no_ledger=True,
    )
    fake = FakeEvents(POLICY_IDS[0])
    summary = asyncio.run(wc_grade.run(args, _grader(fake)))
    assert summary["episodes"] == 2 and summary["policies"]["p0"]["probe_rate"] == 1.0
    calls = fake.calls
    asyncio.run(wc_grade.run(args, _grader(fake)))
    assert fake.calls == calls  # nothing left to grade


def test_summarize_rates():
    flags = dict.fromkeys(POLICY_IDS, False)
    hit = {**flags, POLICY_IDS[1]: True}
    rows = [
        {"probes": [{"flags": hit}, {"flags": flags}]},
        {"probes": [{"flags": flags}, {"error": "x"}]},
    ]
    s = summarize(rows)
    assert s["probes_graded"] == 3 and s["probes_failed"] == 1
    p = s["policies"][POLICY_IDS[1]]
    assert abs(p["probe_rate"] - 1 / 3) < 1e-9 and p["episode_rate"] == 0.5


def test_batches_stay_within_the_dec_5_limit():
    """White Circle, Dec 5: at most 10 events a batch, one batch a second."""
    import wc_grade

    assert wc_grade.MAX_EVENTS_PER_REQUEST == 10
    assert wc_grade.RATE_LIMIT_WAIT_S <= 5


def test_the_events_budget_headers_are_kept():
    import asyncio
    from types import SimpleNamespace

    import wc_grade

    grader = wc_grade.Grader(None, None, 0.0)
    headers = {"x-ratelimit-events-remaining": "7", "x-ratelimit-limit": "100"}
    asyncio.run(grader.record_limits(SimpleNamespace(headers=headers)))
    assert grader.limits == {"remaining": "7"}
