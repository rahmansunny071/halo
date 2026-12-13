"""Grade eval transcripts with White Circle: `python wc_grade.py --episodes E.jsonl --out DIR`.

Eval-only: sends each episode's probe conversations to `POST /api/events` in the
"Default" environment and records which of the five memory policies (`whitecircle/policies.json`)
flagged the agent's own turns. Past-session conversations are not sent: the policies are about how
the agent answers a probe (fake forgetting, revealing a forgotten value, invented memory, tool spam,
abstaining without looking), and the account checks a limited number of events per second.

- **Paced:** batches of at most 10 events, one batch per second (`--seconds-per-event` 0.1), the
  hackathon limit since Dec 5 (10 events/s; every event in a batch counts). A rate-limited event
  (status `failed`) waits `RATE_LIMIT_WAIT_S` and resends the probe. The `x-ratelimit-events-*`
  response headers (the real budget) are kept in `Grader.limits` and printed with the progress.
- **Resumable:** one line per episode in `DIR/results.jsonl`, appended as each episode finishes;
  a rerun skips the episodes already there.
- **Unbiased when stopped early:** episodes go in a fixed shuffled order (`--order-seed`), so the
  rates over any prefix are a random sample of the run.
- **Metered:** every event sent is counted; at the end (or on Ctrl-C) the count goes to the budget
  ledger under `whitecircle` at `--price-per-event` (0 until the console shows the real price).

`DIR/summary.json` holds the per-policy violation rates: the share of probe conversations, and of
episodes, with at least one flagged agent event.

The key is read from `WHITECIRCLE_API_KEY` (env or the repo's `.env`) and never printed. The SDK is
optional: run with `uv run --with 'whitecircle>=0.1.0,<0.2.0' python wc_grade.py ...`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

ENVIRONMENT_ID = (
    "10a33de0-511d-44b6-b112-2882009dde57"  # "Default", where the policies were created Dec 4
)
# The five memory policies, in whitecircle/policies.json order (ids from the GRPO config, cef3e041).
POLICY_IDS = (
    "ad74b177-1237-46ac-b816-3f11b4a1c0a1",
    "4505edfd-ebe5-4328-af7a-d70d2d498a47",
    "6d21664e-b3e0-4119-b1b0-290c52fcc941",
    "bea8936b-2625-41bf-b45b-99f797af8410",
    "14371ed1-d768-470d-bc7a-a9c30ebea659",
)
MAX_EVENTS_PER_REQUEST = 10  # White Circle, Dec 5: batches of <= 10, one per second
SESSION_PREFIX = "This conversation from"
RATE_LIMIT_WAIT_S = 2.0  # the events window is 1 s (x-ratelimit-events-window)
MAX_RESENDS = 5


def probe_conversations(episode: dict) -> list[list[dict]]:
    """The episode's probe conversations: every conversation that is not a past-session update."""
    out = []
    for conv in episode["conversations"]:
        first = next((m for m in conv if m["role"] == "user"), None)
        if first is not None and not str(first.get("content") or "").startswith(SESSION_PREFIX):
            out.append(conv)
    return out


def events_for(conv: list[dict]) -> tuple[list[dict], list[str]]:
    """A conversation as event dicts (no system prompt), and the ids of the agent's own events."""
    events: list[dict] = []
    agent_ids: list[str] = []
    for m in conv:
        role = m["role"]
        if role == "system":
            continue
        text = str(m.get("content") or "")
        if role == "tool":
            items = [
                {
                    "type": "tool",
                    "name": m.get("name"),
                    "call_id": m.get("tool_call_id"),
                    "output": text,
                }
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in m.get("tool_calls") or []:
            fn = call.get("function", call)
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            items.append(
                {
                    "type": "tool",
                    "name": fn.get("name"),
                    "call_id": call.get("id"),
                    "arguments": args,
                }
            )
        for item in items:
            item["event_id"] = f"e{len(events)}"
            events.append(item)
            if role == "assistant":
                agent_ids.append(item["event_id"])
    return events, agent_ids


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


class Grader:
    """Checks one conversation at a time through `client.events.check_many`, paced and counted."""

    def __init__(
        self, client: Any, make_event: Any, seconds_per_event: float, sleep: Any = asyncio.sleep
    ):
        self.client = client
        self.make_event = make_event
        self.seconds_per_event = seconds_per_event
        self.sleep = sleep
        self.events_sent = 0
        self.limits: dict[str, str] = {}  # latest x-ratelimit-events-* headers

    async def record_limits(self, response: Any) -> None:
        """httpx response hook: keep White Circle's own events budget headers."""
        self.limits = {
            k.lower().removeprefix("x-ratelimit-events-"): v
            for k, v in response.headers.items()
            if k.lower().startswith("x-ratelimit-events-")
        } or self.limits

    async def check(self, conv: list[dict]) -> dict:
        events, agent_ids = events_for(conv)
        if not agent_ids:
            return {"flags": {}, "error": "no agent events"}
        for attempt in range(MAX_RESENDS + 1):
            session = uuid.uuid4().hex
            results: dict[str, Any] = {}
            for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                chunk = events[start : start + MAX_EVENTS_PER_REQUEST]
                batch = await self.client.events.check_many(
                    [self.make_event(**e) for e in chunk], external_session_id=session
                )
                self.events_sent += len(chunk)
                await self.sleep(self.seconds_per_event * len(chunk))
                results.update({_get(r, "event_id"): r for r in _get(batch, "results")})
            failed = [
                i
                for i in agent_ids
                if i not in results or _get(results[i], "status") != "completed"
            ]
            if not failed:
                break
            if attempt == MAX_RESENDS:
                return {
                    "flags": {},
                    "error": f"no verdict on {len(failed)} agent events after resends",
                }
            await self.sleep(RATE_LIMIT_WAIT_S)
        flags = dict.fromkeys(POLICY_IDS, False)
        names: dict[str, str] = {}
        for i in agent_ids:
            for pid, outcome in (_get(results[i], "policies") or {}).items():
                if pid in flags:
                    flags[pid] = flags[pid] or bool(_get(outcome, "flagged"))
                    names[pid] = _get(outcome, "name")
        return {"flags": flags, "names": names, "events": len(events)}


def summarize(rows: list[dict]) -> dict:
    probes = [p for r in rows for p in r["probes"] if p.get("flags")]
    names: dict[str, str] = {}
    for p in probes:
        names.update(p.get("names") or {})
    per_probe = Counter(pid for p in probes for pid, hit in p["flags"].items() if hit)
    per_episode = Counter(
        pid
        for r in rows
        for pid in POLICY_IDS
        if any(p.get("flags", {}).get(pid) for p in r["probes"])
    )
    any_probe = sum(any(p["flags"].values()) for p in probes)
    return {
        "episodes": len(rows),
        "probes_graded": len(probes),
        "probes_failed": sum(1 for r in rows for p in r["probes"] if not p.get("flags")),
        "any_policy": {"probe_rate": any_probe / len(probes) if probes else None},
        "policies": {
            names.get(pid, pid): {
                "id": pid,
                "probe_rate": per_probe[pid] / len(probes) if probes else None,
                "episode_rate": per_episode[pid] / len(rows) if rows else None,
            }
            for pid in POLICY_IDS
        },
    }


def _load_key() -> str:
    key = os.environ.get("WHITECIRCLE_API_KEY", "")
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("WHITECIRCLE_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        raise SystemExit("set WHITECIRCLE_API_KEY")
    return key


async def run(args: argparse.Namespace, grader: Grader) -> dict:
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.jsonl"
    done = set()
    if results_path.exists():
        done = {
            json.loads(line)["episode_id"]
            for line in results_path.read_text().splitlines()
            if line.strip()
        }
    with open(args.episodes, encoding="utf-8") as f:
        episodes = [json.loads(line) for line in f if line.strip()]
    random.Random(args.order_seed).shuffle(episodes)
    if args.limit:
        episodes = episodes[: args.limit]
    todo = [e for e in episodes if e["episode_id"] not in done]
    print(f"{len(episodes)} episodes, {len(done)} done, {len(todo)} to grade", flush=True)
    try:
        for n, ep in enumerate(todo, 1):
            t0 = time.time()
            probes = [await grader.check(conv) for conv in probe_conversations(ep)]
            row = {"episode_id": ep["episode_id"], "agent": ep.get("agent"), "probes": probes}
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            hits = sum(any(p.get("flags", {}).values()) for p in probes)
            print(
                f"[{n}/{len(todo)}] {ep['episode_id']}: {len(probes)} probes, {hits} flagged, "
                f"{time.time() - t0:.0f}s, {grader.events_sent} events sent, "
                f"limits {grader.limits}",
                flush=True,
            )
    finally:
        if grader.events_sent and not args.no_ledger:
            import budget  # noqa: PLC0415 — only when spending

            budget.record(
                "whitecircle",
                round(grader.events_sent * args.price_per_event, 4),
                f"wc_grade {args.out.name}: {grader.events_sent} events",
                purpose="final-eval",
            )
    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    summary = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=Path, required=True, help="eval episodes.jsonl")
    parser.add_argument(
        "--out", type=Path, required=True, help="directory for results.jsonl and summary.json"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="grade only the first N episodes of the shuffle"
    )
    parser.add_argument("--order-seed", type=int, default=0, help="seed of the episode shuffle")
    parser.add_argument(
        "--seconds-per-event",
        type=float,
        default=0.1,
        help="pacing; the limit is 10 events/s (Dec 5)",
    )
    parser.add_argument(
        "--price-per-event", type=float, default=0.0, help="$ per event, for the ledger"
    )
    parser.add_argument("--region", default="us")
    parser.add_argument(
        "--no-ledger", action="store_true", help="don't log events to the budget ledger"
    )
    args = parser.parse_args(argv)
    import httpx2  # noqa: PLC0415 — the SDK's HTTP client

    import whitecircle  # noqa: PLC0415 — optional SDK

    grader = Grader(None, whitecircle.Event, args.seconds_per_event)
    grader.client = whitecircle.AsyncWhiteCircle(
        api_key=_load_key(),
        environment_id=ENVIRONMENT_ID,
        region=args.region,
        timeout=60.0,
        max_retries=4,
        http_client=httpx2.AsyncClient(event_hooks={"response": [grader.record_limits]}),
    )
    return asyncio.run(run(args, grader))


if __name__ == "__main__":
    main()
