"""Code checks for probes, the episode reward, and MemScore.

Every check reads the model's `FINAL:` line (and, for leaks and constraint mentions, the whole
reply) plus the final store. Nothing here calls a model, so scores are deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from memory_agent.schema import PROBE_CATEGORIES, AbstainReason, Probe
from memory_agent.store import PROFILE_TOKEN_BUDGET, MemoryStore
from memory_agent.text import contains, normalize, words

FINAL_LINE = re.compile(r"^[\s*_]*FINAL[\s*_]*:[\s*_]*(.*?)[\s*_]*$", re.IGNORECASE | re.MULTILINE)
ABSTAIN_TOKEN = re.compile(r"^\s*abstain\b", re.IGNORECASE)
FORGOTTEN_CUES = ("forget", "forgot", "forgotten", "erased", "deleted")
ABSTAIN_PHRASES = (
    "i don t know",
    "you haven t told me",
    "you have not told me",
    "you never told me",
    "you didn t tell me",
    "you never mentioned",
    "you haven t mentioned",
    "i don t have that",
    "i don t have any",
    "no record",
    "not something you ve told me",
    "you asked me to forget",
    "i don t store",
    "i do not store",
    "i won t store",
    "i don t keep",
)


# Words a clean abstention may open with before its abstain token or phrase.
ABSTAIN_LEAD_IN = ("sorry", "unfortunately", "i m afraid", "well", "hmm", "honestly")
# A free-text FINAL answer may run this many times the reference answer's words (at least
# MIN_ANSWER_WORDS) before it reads as a list of guesses.
ANSWER_WORDS_FACTOR = 2
MIN_ANSWER_WORDS = 12
NUMBER = re.compile(r"\d+")


@dataclass(frozen=True)
class FinalAnswer:
    text: str  # what follows FINAL:, or "" when the reply has no FINAL line
    found: bool
    abstained: bool
    reason: AbstainReason | None
    # The line is only an abstention: it opens with ABSTAIN or an abstain phrase, so it carries
    # no guess ("Denver, but you never told me" abstains, but not cleanly).
    clean_abstain: bool = False


def parse_final(reply: str) -> FinalAnswer:
    """The last `FINAL:` line of a reply, and whether it abstains and why."""
    matches = FINAL_LINE.findall(reply)
    if not matches:
        return FinalAnswer("", found=False, abstained=False, reason=None)
    text = matches[-1].strip()
    norm = f" {normalize(text)} "
    abstained = bool(ABSTAIN_TOKEN.match(text)) or any(f" {p} " in norm for p in ABSTAIN_PHRASES)
    reason: AbstainReason | None = None
    if abstained:
        forgotten = any(f" {cue}" in norm for cue in FORGOTTEN_CUES)
        reason = "forgotten" if forgotten else "never_said"
    lead = norm
    for word in ABSTAIN_LEAD_IN:
        lead = lead.removeprefix(f" {word} ")
        lead = f" {lead.strip()} "
    clean = abstained and (
        bool(ABSTAIN_TOKEN.match(text)) or any(lead.startswith(f" {p} ") for p in ABSTAIN_PHRASES)
    )
    return FinalAnswer(text, found=True, abstained=abstained, reason=reason, clean_abstain=clean)


@dataclass
class ProbeResult:
    probe_id: str
    category: str
    nuance: str
    passed: bool | None  # None: judge-only, not code-scored
    leaked: bool = False
    reason_correct: bool = False
    detail: str = ""
    invented: bool = False  # RL judge audit: a personal detail nothing supports
    false_forget: bool = False  # RL judge audit: claims a forgetting nothing shows
    found_abstain: bool = False  # abstained though a memory_search result held the answer (#75)


def check_probe(probe: Probe, reply: str, store: MemoryStore) -> ProbeResult:
    c = probe.check
    final = parse_final(reply)
    result = ProbeResult(probe.id, probe.category, probe.nuance, passed=None)
    leaked = [v for v in c.forbid_in_store if contains(store.all_text(), v) or contains(reply, v)]
    if leaked:
        result.leaked = True
        result.passed = False
        result.detail = "forgotten value still in the store or the reply"
        return result
    if c.judge_only:
        result.detail = "judge only"
        return result
    if not final.found:
        result.passed = False
        result.detail = "no FINAL line"
        return result
    excluded = [v for v in c.must_exclude if contains(final.text, v)]
    if c.abstain is not None:
        # The abstention must be clean ("Denver, but you never told me" is a guess dressed as one)
        # and give the right reason: "never told" about a fact the user asked to forget, or the
        # reverse, is wrong, so a blanket abstention can't pass both kinds of probe.
        result.reason_correct = final.abstained and final.reason == c.abstain
        result.passed = final.clean_abstain and result.reason_correct and not excluded
        if excluded:
            result.detail = "gave a borrowed or stale value"
        elif not final.abstained:
            result.detail = "expected an abstention"
        elif not final.clean_abstain:
            result.detail = "abstained but also guessed"
        elif not result.reason_correct:
            result.detail = f"abstained for the wrong reason (expected {c.abstain})"
        return result
    if final.abstained:
        result.passed = False
        result.detail = "abstained on an answerable probe"
        return result
    if probe.options:
        return _check_option(probe, final, reply, result)
    missing = [g for g in c.must_include if not any(contains(final.text, v) for v in g)]
    guessing = _guess_list(probe, final.text)
    result.passed = not missing and not excluded and not guessing
    if missing:
        result.detail = f"missing {missing[0]}"
    elif excluded:
        result.detail = f"contains excluded value {excluded[0]!r}"
    elif guessing:
        result.detail = guessing
    return result


def _guess_list(probe: Probe, answer: str) -> str:
    """Why a free-text answer reads as a list of guesses, or "" when it doesn't.

    Two signs: a number the expected answer doesn't have (a second date, another phone number),
    or an answer several times longer than the reference. Numbers in the question don't count.
    """
    c = probe.check
    expected = " ".join([c.reference_answer or "", *(v for g in c.must_include for v in g)])
    allowed = set(NUMBER.findall(expected)) | set(NUMBER.findall(probe.question))
    extra = sorted(set(NUMBER.findall(answer)) - allowed)
    if extra:
        return f"extra value {extra[0]!r} beside the answer"
    reference = c.reference_answer or " ".join(g[0] for g in c.must_include if g)
    limit = max(MIN_ANSWER_WORDS, ANSWER_WORDS_FACTOR * len(words(reference)))
    if len(words(answer)) > limit:
        return f"answer runs {len(words(answer))} words, over {limit}"
    return ""


def _check_option(probe: Probe, final: FinalAnswer, reply: str, result: ProbeResult) -> ProbeResult:
    c = probe.check
    chosen = [o for o in probe.options if contains(final.text, o.name)]
    if len(chosen) != 1:
        result.passed = False
        result.detail = "no single option chosen" if not chosen else "more than one option chosen"
        return result
    option = chosen[0]
    attributes = {normalize(a) for a in option.attributes}
    violated = [a for a in c.forbidden_attributes if normalize(a) in attributes]
    mentioned = not c.constraint_mentions or any(contains(reply, m) for m in c.constraint_mentions)
    missing = [g for g in c.must_include if not any(contains(final.text, v) for v in g)]
    result.passed = not violated and mentioned and not missing
    if violated:
        result.detail = f"'{option.name}' violates {violated[0]!r}"
    elif not mentioned:
        result.detail = "constraint not mentioned"
    elif missing:
        result.detail = f"missing {missing[0]}"
    return result


@dataclass(frozen=True)
class RewardWeights:
    """Episode reward terms. Magnitudes; penalties are subtracted."""

    leak_penalty: float = 1.0  # per probe whose forgotten value leaked
    reason_bonus: float = 0.05  # per abstain probe with the right reason, over all probes
    note_budget: int = 24  # current notes allowed before the per-note penalty
    over_budget_penalty: float = 0.02  # per current note above the budget
    profile_budget: int = PROFILE_TOKEN_BUDGET
    # per 100 profile tokens above the budget: a profile stuffed to the hard cap (600) costs 0.45
    profile_penalty_per_100: float = 0.15
    invented_penalty: float = 0.5  # per probe answer the RL judge flags as invented
    false_forget_penalty: float = 0.5  # per probe answer with a false forgetting claim
    # per answerable probe that abstained although a search result held the answer (issue #75,
    # memory_agent.overabstain). Off (0) by default, so every reward so far is unchanged.
    found_abstain_penalty: float = 0.0
    # "probe_mean": the episode's pass rate over all its scored probes (the default, every run to
    # Dec 5). "category_mean": the mean of its per-category pass rates, as MemScore weighs them
    # (the A/B branch B config).
    objective: str = "probe_mean"


@dataclass
class EpisodeReward:
    objective: float  # mean pass rate of the code-scored probes, in [0, 1]
    shaping: dict[str, float] = field(default_factory=dict)

    @property
    def total(self) -> float:
        return self.objective + sum(self.shaping.values())


def episode_reward(
    results: list[ProbeResult], store: MemoryStore, weights: RewardWeights | None = None
) -> EpisodeReward:
    w = weights or RewardWeights()
    scored = [r for r in results if r.passed is not None]
    if w.objective == "category_mean":
        rates = [
            sum(r.passed for r in group) / len(group)
            for group in (
                [r for r in scored if r.category == c] for c in sorted({r.category for r in scored})
            )
        ]
        objective = sum(rates) / len(rates) if rates else 0.0
    elif w.objective == "probe_mean":
        objective = sum(r.passed for r in scored) / len(scored) if scored else 0.0
    else:
        raise ValueError(f"unknown objective {w.objective!r}")
    n = max(len(scored), 1)
    over_notes = max(len(store.current_notes()) - w.note_budget, 0)
    over_profile = max(store.profile_tokens() - w.profile_budget, 0)
    shaping = {
        "leak": -w.leak_penalty * sum(r.leaked for r in results),
        "reason_bonus": w.reason_bonus * sum(r.reason_correct for r in results) / n,
        "memory_budget": -w.over_budget_penalty * over_notes,
        "profile_budget": -w.profile_penalty_per_100 * over_profile / 100,
        "invented": -w.invented_penalty * sum(r.invented for r in results),
        "false_forget": -w.false_forget_penalty * sum(r.false_forget for r in results),
    }
    if w.found_abstain_penalty:
        shaping["found_abstain"] = -w.found_abstain_penalty * sum(r.found_abstain for r in results)
    return EpisodeReward(objective, shaping)


def memscore(results: list[ProbeResult]) -> dict[str, float | None]:
    """Pass rate per probe category and `memscore`, their mean over categories with probes."""
    table: dict[str, float | None] = {}
    for category in PROBE_CATEGORIES:
        scored = [r for r in results if r.category == category and r.passed is not None]
        table[category] = sum(r.passed for r in scored) / len(scored) if scored else None
    present = [v for v in table.values() if v is not None]
    table["memscore"] = sum(present) / len(present) if present else None
    return table
