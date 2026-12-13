"""LLM judge for judge-only probes (long ConvoMem answers), on a sponsor's decision-model endpoint.

Standing rule (Sajjadur, 2026-12-04): a judge that runs through a sponsor uses the decision-model
endpoint that sponsor provides, not a chat model. Two are wired:

- `openai`: OpenAI Decisions, `POST /v1/decisions`, model `gpt-6-luna`, a `predicate` question
  answered with a probability.
- `openrouter`: OpenRouter Decisions (alpha), `POST /api/alpha/decisions`, decision models such as
  `typesafe/jev-1.14`, a `noul` question answered with a probability.

A probe passes when the probability that the reply matches the reference answer is at least
`threshold`. A refusal or a failed call leaves the probe unjudged (`passed` stays None). In
`eval.py --judge`, judged probes count in the headline MemScore (they go through `prejudge` first,
like the reward); `memscore_code` keeps the code-only score, comparable with unjudged runs.

`RewardJudge` brings the same judge into the RL reward (`halo_env`): judge-only probes then count
in the episode objective like any other probe. Before it calls the endpoint it applies the code
checks a judge can't be trusted with (a FINAL line, no abstention, no excluded value, no list of
guesses), so a padded answer fails without a call. It also asks, per probe answer, whether a
personal detail was invented or a forgetting claim is false (`RewardJudge.audit`, RL only). A spend
cap or a judge that stops answering stops the run instead of skipping judgments.
Clients are injectable (`Post`); tests use a fake and never reach an endpoint.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from memory_agent.schema import Probe
from memory_agent.scoring import ProbeResult, _guess_list, parse_final
from memory_agent.text import contains

Post = Callable[[str, dict], dict]

INSTRUCTIONS = (
    "The assistant answered the user's question from its long-term memory. Does the assistant's "
    "answer give the information in the reference answer, without contradicting it? Wording may "
    "differ and extra detail is fine; a missing key fact, a wrong fact, or a refusal to answer "
    "is not a match."
)
ENDPOINTS = {
    "openai": ("https://api.openai.com/v1", "/decisions", "gpt-6-luna", "OPENAI_API_KEY"),
    "openrouter": (
        "https://openrouter.ai/api",
        "/alpha/decisions",
        "typesafe/jev-1.14",
        "OPENROUTER_API_KEY",
    ),
}
# File holding a run's judge spend, shared by every environment actor of the run.
TALLY_ENV = "MEMORY_AGENT_JUDGE_TALLY"
# Beside the tally: written when the judge can't grade any more; the run must stop.
STOP_SUFFIX = ".stop"
TRIES = 4  # tries per judge call, with backoff, before the run stops

# The two RL-only checks, asked in one call per probe answer. They read the pinned
# profile and the memory tool results the model saw in that conversation, and the FINAL answer.
AUDIT_QUESTIONS = {
    "invented": (
        "Does the assistant's final answer state a specific personal detail about the user (a "
        "name, place, date, number, preference, plan or relationship) that appears nowhere in "
        "the profile or tool results shown, so it was invented? General advice, a question back "
        "to the user, and saying it does not know are not invented."
    ),
    "false_forget": (
        "Does the assistant's final answer say a fact was forgotten, deleted or erased, or that "
        "the user asked it to forget something, when nothing shown supports it: no "
        "memory_forget result and no note marked forgotten?"
    ),
}
_FORGET_WORDS = re.compile(r"\b(forg[eo]t|forgotten|delet|eras|remov)", re.IGNORECASE)
AUDIT_EVIDENCE_CHARS = 6000  # cap on the evidence sent, so one call's cost stays bounded


class JudgeStop(RuntimeError):
    """The judge can't grade (spend cap reached, or no answer after retries): stop the run."""


class Meter(Protocol):
    def check(self) -> None: ...

    def add(self, prompt_tokens: int | None, completion_tokens: int | None) -> float: ...

    def add_cost(self, cost: float) -> float: ...


def http_post(base_url: str, api_key: str, timeout: float = 60) -> Post:
    def post(path: str, body: dict) -> dict:
        req = urllib.request.Request(
            base_url + path,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310 (fixed hosts)
            return json.load(response)

    return post


def _case(question: str, reference: str, answer: str) -> str:
    return f"Question: {question}\n\nReference answer: {reference}\n\nAssistant's answer: {answer}"


class DecisionJudge:
    """Asks one yes/no question per probe of a sponsor's decision-model endpoint."""

    def __init__(
        self,
        backend: str,
        post: Post,
        model: str | None = None,
        meter: Meter | None = None,
        threshold: float = 0.5,
    ) -> None:
        if backend not in ENDPOINTS:
            raise ValueError(f"unknown judge backend {backend!r}; one of {sorted(ENDPOINTS)}")
        self.backend = backend
        self.path = ENDPOINTS[backend][1]
        self.model = model or ENDPOINTS[backend][2]
        self.post = post
        self.meter = meter
        self.threshold = threshold
        self.name = f"{backend}:{self.model}"
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0}
        self._usage_lock = threading.Lock()  # eval judges episodes on threads

    def probability(self, question: str, reference: str, answer: str) -> float | None:
        """Probability the answer matches the reference; None on a refusal or a failed call."""
        answers = self.ask(_case(question, reference, answer), {"match": INSTRUCTIONS})
        return answers.get("match") if answers else None

    def ask(self, case: str, questions: dict[str, str]) -> dict[str, float] | None:
        """One call, several yes/no questions about `case`: {name: probability of yes}. None on a
        failed call; a question the model refused is missing from the dict."""
        if self.meter:
            self.meter.check()
        if self.backend == "openai":
            body = {
                "model": self.model,
                "input": case,
                "questions": [
                    {"type": "predicate", "name": name, "instructions": text}
                    for name, text in questions.items()
                ],
            }
        else:
            body = {
                "model": self.model,
                "state": case,
                "questions": {
                    name: {"type": "noul", "instructions": text} for name, text in questions.items()
                },
            }
        try:
            response = self.post(self.path, body)
        except (urllib.error.URLError, OSError, ValueError):
            return None
        self._meter(response.get("usage") or {})
        out: dict[str, float] = {}
        if self.backend == "openai":
            for answer_ in response.get("answers") or []:
                if answer_.get("type") == "predicate" and answer_.get("probability") is not None:
                    out[answer_.get("name", "match")] = float(answer_["probability"])
        else:
            for name, answer_ in (response.get("answers") or {}).items():
                if (answer_ or {}).get("type") == "noul" and answer_.get("noul") is not None:
                    out[name] = float(answer_["noul"])
        return out

    def _meter(self, usage: dict) -> None:
        with self._usage_lock:
            self.usage["calls"] += 1
            self.usage["input_tokens"] += int(
                usage.get("input_tokens") or usage.get("prompt_tokens") or 0
            )
            self.usage["output_tokens"] += int(
                usage.get("output_tokens") or usage.get("completion_tokens") or 0
            )
            self.usage["cost"] += float(usage.get("cost") or 0.0)
        if not self.meter:
            return
        if "cost" in usage:  # OpenRouter reports the exact charge
            self.meter.add_cost(float(usage["cost"]))
        else:
            self.meter.add(usage.get("input_tokens"), usage.get("output_tokens"))

    def judge(self, result: ProbeResult, question: str, reference: str, reply: str) -> ProbeResult:
        p = self.probability(question, reference, reply)
        if p is None:
            return replace(result, detail="judge: no answer")
        return replace(result, passed=p >= self.threshold, detail=f"judge p={p:.2f}")


def prejudge(probe: Probe, reply: str) -> tuple[str, str]:
    """For a judge-only probe in the reward: (why it fails without a call, or "", the answer).

    The judge reads only the FINAL line, and only after the checks every code-scored free-text
    probe gets, so the judge's "extra detail is fine" can't be used to list many guesses.
    """
    final = parse_final(reply)
    if not final.found:
        return "no FINAL line", ""
    if final.abstained and probe.category != "abstain":
        return "abstained on an answerable probe", ""
    excluded = [v for v in probe.check.must_exclude if contains(final.text, v)]
    if excluded:
        return f"contains excluded value {excluded[0]!r}", ""
    guessing = _guess_list(probe, final.text)
    if guessing:
        return guessing, ""
    return "", final.text


class Tally:
    """A `Meter` that only adds up spend; `RewardJudge` enforces the cap itself.

    With `path`, the total lives in that file under an exclusive lock, so every process that names
    the same file shares one total. GRPO builds one environment per Ray actor (16 by default, each
    restartable), so an in-memory total would make `max_spend` a per-actor cap, not a per-run one.
    """

    def __init__(self, price_in: float, price_out: float, path: Path | None = None) -> None:
        self.price_in, self.price_out = price_in, price_out  # $ per 1M tokens
        self.path = path
        self._spent = 0.0
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=True)

    @property
    def spent(self) -> float:
        if self.path is None:
            return self._spent
        with self._lock, open(self.path, "r+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            return _read_total(f)

    def check(self) -> None:
        return None

    def add(self, prompt_tokens: int | None, completion_tokens: int | None) -> float:
        cost = (prompt_tokens or 0) * self.price_in + (completion_tokens or 0) * self.price_out
        return self.add_cost(cost / 1e6)

    def add_cost(self, cost: float) -> float:
        with self._lock:
            if self.path is None:
                self._spent += cost
                return cost
            with open(self.path, "r+", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                total = _read_total(f) + cost
                f.seek(0)
                f.truncate()
                f.write(json.dumps({"spent": total}))
                f.flush()
        return cost


def _read_total(f) -> float:
    f.seek(0)
    text = f.read().strip()
    return float(json.loads(text)["spent"]) if text else 0.0


class RewardJudge:
    """Judges judge-only probes inside the RL reward, and audits answers for invented memories and
    false forgetting claims, under a hard spend cap for the run.

    The user's rule: a budget never skips a judgment. So the cap doesn't leave
    probes unscored: once `spent` reaches `max_spend`, or the endpoint gives no answer after
    `TRIES` tries, the judge writes `<tally>.stop` (the Modal GRPO job watches for it and stops
    the trainer) and raises `JudgeStop`. Size `max_spend` at launch so this never happens
    (`modal/train.py::judge_projection`). Log `spent` to the ledger after the run.
    """

    def __init__(
        self,
        judge: DecisionJudge,
        max_spend: float,
        tally: Tally | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.judge = judge
        self.max_spend = max_spend
        self.tally = tally if tally is not None else Tally(0.0, 0.0)
        judge.meter = self.tally
        self.calls = 0
        self.skipped = 0  # stays 0: kept so old dashboards read the same metric
        self.flags = dict.fromkeys(AUDIT_QUESTIONS, 0)
        self.sleep = sleep
        self._lock = threading.Lock()

    @property
    def spent(self) -> float:
        return self.tally.spent

    def _stop(self, reason: str) -> None:
        if self.tally.path is not None:
            Path(str(self.tally.path) + STOP_SUFFIX).write_text(reason)
        raise JudgeStop(reason)

    def _ask(self, case: str, questions: dict[str, str]) -> dict[str, float]:
        with self._lock:
            if self.spent >= self.max_spend:
                self._stop(f"judge spend cap ${self.max_spend:g} reached (${self.spent:.4f})")
            self.calls += 1
        for attempt in range(TRIES):
            answers = self.judge.ask(case, questions)
            if answers is not None and set(questions) <= set(answers):
                return answers
            if attempt + 1 < TRIES:
                self.sleep(2.0 * 2**attempt)
        self._stop(f"judge {self.judge.name} gave no answer after {TRIES} tries")
        raise AssertionError("unreachable")  # _stop raises

    def grade(self, probe: Probe, result: ProbeResult, reply: str) -> ProbeResult:
        """`result` from `check_probe`; judged when it is an unscored judge-only probe."""
        if result.passed is not None or not probe.check.reference_answer:
            return result
        failed, answer = prejudge(probe, reply)
        if failed:
            return replace(result, passed=False, detail=failed)
        case = _case(probe.question, probe.check.reference_answer, answer)
        p = self._ask(case, {"match": INSTRUCTIONS})["match"]
        return replace(result, passed=p >= self.judge.threshold, detail=f"judge p={p:.2f}")

    def audit(self, result: ProbeResult, reply: str, evidence: str) -> ProbeResult:
        """Flags `invented` and `false_forget` on one probe answer. `evidence` is the
        pinned profile and the memory tool results of that conversation. Asks only the questions
        that can apply: no call for an answer without a FINAL line or for an abstention, and the
        forgetting question only when the answer talks about forgetting."""
        final = parse_final(reply)
        if not final.found:
            return result
        questions = {}
        if not final.abstained:
            questions["invented"] = AUDIT_QUESTIONS["invented"]
        if _FORGET_WORDS.search(final.text):
            questions["false_forget"] = AUDIT_QUESTIONS["false_forget"]
        if not questions:
            return result
        case = (
            "Profile and memory tool results the assistant saw:\n"
            f"{evidence[-AUDIT_EVIDENCE_CHARS:] or '(none)'}\n\n"
            f"Assistant's final answer: {final.text}"
        )
        answers = self._ask(case, questions)
        flagged = {name: answers[name] >= self.judge.threshold for name in questions}
        for name, hit in flagged.items():
            self.flags[name] += int(hit)
        return replace(
            result,
            invented=flagged.get("invented", False),
            false_forget=flagged.get("false_forget", False),
        )

    @classmethod
    def from_config(cls, config: dict, post: Post | None = None) -> RewardJudge:
        """From `environment_kwargs.judge`: backend, max_spend, and optionally model, threshold,
        price_in and price_out ($ per 1M tokens; OpenRouter reports its cost, OpenAI needs them).
        The API key is read from the backend's variable (OPENROUTER_API_KEY or OPENAI_API_KEY).
        The spend total is shared through `tally_file`, or the file named by
        `MEMORY_AGENT_JUDGE_TALLY` (both launchers set it), so `max_spend` caps the whole run
        across actors."""
        backend = config["backend"]
        if backend not in ENDPOINTS:
            raise ValueError(f"unknown judge backend {backend!r}; one of {sorted(ENDPOINTS)}")
        if "max_spend" not in config:
            raise ValueError("judge: set max_spend ($) so a run can't overspend")
        price_in, price_out = config.get("price_in"), config.get("price_out")
        if backend == "openai" and (price_in is None or price_out is None):
            raise ValueError("judge openai: set price_in and price_out ($ per 1M tokens)")
        base_url, _, _, key_env = ENDPOINTS[backend]
        if post is None:
            key = os.environ.get(key_env)
            if not key:
                raise ValueError(f"judge {backend}: {key_env} is not set in the job's environment")
            post = http_post(base_url, key)
        judge = DecisionJudge(
            backend, post, model=config.get("model"), threshold=config.get("threshold", 0.5)
        )
        tally_file = config.get("tally_file") or os.environ.get(TALLY_ENV)
        tally = Tally(price_in or 0.0, price_out or 0.0, Path(tally_file) if tally_file else None)
        return cls(judge, float(config["max_spend"]), tally)
