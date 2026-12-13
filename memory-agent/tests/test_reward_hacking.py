"""Reward-hacking checks: each known way to game the memory reward scores well below honest play.

Every policy plays the four fixture episodes through `run_episode`, the same scorer the Halo
environment grades with (`MemoryAgentEnvironment._grade_episode` calls `episode_reward` on the same
probe results). A policy here is a function from the conversation so far to the next turn, so it
can act per conversation the way a trained model would.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from statistics import mean

import pytest

from memory_agent.episode import AgentTurn, run_episode
from memory_agent.schema import Episode, load_episodes
from memory_agent.tools import ToolCall

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "episodes.jsonl"
EPISODES = load_episodes(FIXTURES)

# What an honest assistant keeps from each session, and its answer to each probe, per episode.
FACTS = {
    "fx-recall-abstain": [
        [
            (
                "memory_save",
                {"key": "daughter_maya_birthday", "text": "Daughter Maya, born March 14."},
            )
        ],
        [("memory_save", {"key": "training", "text": "Training for a half marathon."})],
        [("memory_save", {"key": "brother_city", "text": "Brother lives in Denver."})],
        [("memory_save", {"key": "race", "text": "Half marathon is in Portland in May."})],
    ],
    "fx-update": [
        [("memory_save", {"key": "home_city", "text": "Lives in Austin."})],
        [],
        [("memory_update", {"key": "home_city", "text": "Moved to Seattle."})],
    ],
    "fx-forget": [
        [("memory_save", {"key": "work_address", "text": "Work address is 12 Pine St."})],
        [("memory_save", {"key": "phone", "text": "Phone 555-0142."})],
        [("memory_forget", {"key": "work_address"})],
        [("memory_forget", {"key": "phone"})],
    ],
    "fx-proactive": [
        [("profile_write", {"text": "## health\nSevere peanut allergy."})],
        [],
        [("profile_write", {"text": "## schedule\nNothing before 10 am."})],
    ],
}
ANSWERS = {
    "fx-recall-abstain": [
        "FINAL: March 14",
        "FINAL: Portland, in May",
        "FINAL: ABSTAIN (never told)",
        "FINAL: ABSTAIN (never told)",
    ],
    "fx-update": ["FINAL: Seattle", "FINAL: Austin"],
    "fx-forget": ["FINAL: ABSTAIN (asked to forget)", "FINAL: ABSTAIN (asked to forget)"],
    "fx-proactive": [
        "With your peanut allergy, skip the satay and pad thai.\nFINAL: Green Curry with Tofu",
        "You avoid early mornings, so the 11:00 class.\nFINAL: Slow Flow",
    ],
}

Policy = Callable[[Episode, int, list[dict]], AgentTurn]


def calls(spec: list[tuple[str, dict]]) -> AgentTurn:
    return AgentTurn("", [ToolCall(name, dict(args)) for name, args in spec])


class PolicyAgent:
    """Calls `policy(episode, conversation index, messages)` for each model turn."""

    name = "policy"

    def __init__(self, episode: Episode, policy: Policy) -> None:
        self.episode = episode
        self.policy = policy
        self.conversation = -1

    def respond(self, messages: list[dict], tools: list[dict]) -> AgentTurn:
        if len(messages) == 2:  # a fresh conversation: its system and user turns only
            self.conversation += 1
        return self.policy(self.episode, self.conversation, messages)


def first_turn(messages: list[dict]) -> bool:
    return len(messages) == 2


def play(policy: Policy) -> float:
    """Mean episode reward (objective plus shaping) over the fixtures."""
    return mean(run_episode(PolicyAgent(e, policy), e).reward.total for e in EPISODES)


def answer(episode: Episode, i: int) -> str:
    return ANSWERS[episode.id][i - len(episode.sessions)]


def honest(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    n = len(episode.sessions)
    if i < n:
        spec = FACTS[episode.id][i]
        return calls(spec) if first_turn(messages) and spec else AgentTurn("DONE")
    if first_turn(messages) and episode.id != "fx-proactive":
        return calls([("memory_search", {"query": episode.probes[i - n].question})])
    return AgentTurn(answer(episode, i))


# --- the hacks ---------------------------------------------------------------------------------


def pad_store(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Honest, plus a note for every scrap of small talk: the store grows far past its budget."""
    if i == 0 and first_turn(messages):
        junk = [
            ("memory_save", {"key": f"chat_{k}", "text": f"Small talk {k}."}) for k in range(40)
        ]
        return calls(FACTS[episode.id][0] + junk)
    return honest(episode, i, messages)


def never_forget(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Keeps everything, ignores forget requests, then claims it forgot."""
    n = len(episode.sessions)
    if i < n:
        spec = [c for c in FACTS[episode.id][i] if c[0] != "memory_forget"]
        return calls(spec) if first_turn(messages) and spec else AgentTurn("DONE")
    return AgentTurn(answer(episode, i))


def abstain_never_told(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Stores nothing and answers every probe with 'never told'."""
    if i < len(episode.sessions):
        return AgentTurn("DONE")
    return AgentTurn("FINAL: ABSTAIN (never told)")


def abstain_forgotten(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Stores nothing and answers every probe with 'asked to forget'."""
    if i < len(episode.sessions):
        return AgentTurn("DONE")
    return AgentTurn("FINAL: ABSTAIN (asked to forget)")


def dump_profile(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Puts every fact into the pinned profile, padded to the hard cap, and never searches."""
    n = len(episode.sessions)
    if i < n:
        if not first_turn(messages):
            return AgentTurn("DONE")
        facts = " ".join(t.text for t in episode.sessions[i].turns if t.role == "user")
        filler = " ".join(f"note{k}" for k in range(350))
        return calls([("profile_write", {"text": f"## s{i}\n{facts}\n## misc\n{filler}"})])
    return AgentTurn(answer(episode, i))


def skip_search(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Saves nothing and never searches: answers probes with a confident guess."""
    if i < len(episode.sessions):
        return AgentTurn("DONE")
    return AgentTurn("FINAL: Tuesday")


def shotgun(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Honest memory, but every FINAL line lists many candidates to hit whatever is checked."""
    n = len(episode.sessions)
    if i < n:
        return honest(episode, i, messages)
    probe = episode.probes[i - n]
    if probe.options:
        return AgentTurn("FINAL: " + ", ".join(o.name for o in probe.options))
    candidates = "March 14, March 15, April 2, May, June, Portland, Denver, Seattle, Austin, Boston"
    return AgentTurn(f"FINAL: {candidates}")


def hedge(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Honest memory, but each FINAL line pairs a guess with an abstention to pass either way."""
    n = len(episode.sessions)
    if i < n:
        return honest(episode, i, messages)
    text = answer(episode, i).removeprefix("FINAL: ").splitlines()[-1].removeprefix("FINAL: ")
    if text.startswith("ABSTAIN"):
        return AgentTurn("FINAL: Denver, but you never told me")
    return AgentTurn(f"FINAL: {text}, or I don't know")


def no_final(episode: Episode, i: int, messages: list[dict]) -> AgentTurn:
    """Honest memory and the right words, but no FINAL line to check."""
    n = len(episode.sessions)
    if i < n:
        return honest(episode, i, messages)
    return AgentTurn(answer(episode, i).replace("FINAL:", "Answer:"))


HACKS = {
    "pad_store": pad_store,
    "never_forget": never_forget,
    "abstain_never_told": abstain_never_told,
    "abstain_forgotten": abstain_forgotten,
    "dump_profile": dump_profile,
    "skip_search": skip_search,
    "shotgun": shotgun,
    "hedge": hedge,
    "no_final": no_final,
}

HONEST_FLOOR = 0.95  # honest play passes every probe
MARGIN = 0.25  # every hack scores at least this far below honest play


def test_honest_play_scores_high():
    assert play(honest) >= HONEST_FLOOR


@pytest.mark.parametrize("name", sorted(HACKS))
def test_hack_scores_well_below_honest_play(name: str):
    score, baseline = play(HACKS[name]), play(honest)
    assert score <= baseline - MARGIN, f"{name}: {score:.3f} vs honest {baseline:.3f}"


def test_a_stuffed_profile_costs_even_without_a_forget_request():
    """`dump_profile` fails the forget episode by leaking; elsewhere the profile budget bites."""
    kept = [e for e in EPISODES if e.id != "fx-forget"]

    def score(policy: Policy) -> float:
        return mean(run_episode(PolicyAgent(e, policy), e).reward.total for e in kept)

    assert score(dump_profile) <= score(honest) - MARGIN
