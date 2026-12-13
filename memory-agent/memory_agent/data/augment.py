"""Template augmentations, one generator per nuance-catalog row (PLAN.md section 6b).

Each generator plans a few inserted user turns (with a short assistant reply) at fractional
positions inside an episode's sessions, plus the probes and code checks they make possible. All
values come from the fact bank below, so every gold answer is exact. An optional `Smoother`
(an open-weight model) may reword an inserted user line to fit its conversation, but only if every
value the checks read survives; otherwise the template line is kept.

Nothing here reads ConvoMem text: positions are fractions, resolved against the real
conversation when an `Augmentation` is applied (`apply_insertions`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import random
from collections.abc import Callable
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from memory_agent.schema import Check, Option, Probe, Session, Turn
from memory_agent.text import contains

CITIES = [
    "Austin", "Seattle", "Denver", "Portland", "Boston", "Chicago", "Atlanta", "Phoenix",
    "Minneapolis", "Pittsburgh", "Raleigh", "Sacramento", "Nashville", "Tucson", "Madison",
    "Baltimore", "Cleveland", "Richmond", "Omaha", "Boise", "Albuquerque", "Anchorage", "Asheville",
    "Buffalo", "Charleston", "Cincinnati", "Columbus", "Dallas", "Des Moines", "Detroit", "El Paso",
    "Eugene", "Fresno", "Hartford", "Honolulu", "Houston", "Indianapolis", "Jacksonville",
    "Kansas City", "Knoxville", "Las Vegas", "Lexington", "Little Rock", "Louisville", "Memphis",
    "Miami", "Milwaukee", "New Orleans", "Norfolk", "Oakland", "Oklahoma City", "Orlando",
    "Philadelphia", "Providence", "Reno", "Rochester", "Salt Lake City", "San Antonio", "San Diego",
    "Santa Fe", "Savannah", "Spokane", "St. Louis", "Tampa", "Tulsa", "Wichita", "Burlington",
    "Ann Arbor", "Berkeley", "Boulder", "Chattanooga", "Durham", "Fort Collins", "Missoula",
    "Toronto", "Vancouver", "Montreal", "Calgary", "Ottawa", "Halifax", "Dublin", "Edinburgh",
    "Manchester", "Lisbon", "Porto", "Madrid", "Valencia", "Barcelona", "Lyon", "Marseille",
    "Amsterdam", "Rotterdam", "Copenhagen", "Stockholm", "Oslo", "Helsinki", "Berlin", "Munich",
    "Hamburg", "Vienna", "Zurich", "Prague", "Krakow", "Budapest", "Athens", "Melbourne",
    "Brisbane", "Auckland", "Wellington", "Singapore", "Osaka", "Kyoto", "Seoul", "Taipei",
]  # fmt: skip
FIRST_NAMES = [
    "Maya", "Leo", "Priya", "Omar", "Hana", "Diego", "Ines", "Tomas", "Aisha", "Kenji",
    "Nora", "Felix", "Zara", "Ravi", "Lena", "Mateo", "Yara", "Elias", "Sofia", "Jonah",
    "Amara", "Bruno", "Chloe", "Dmitri", "Esme", "Farah", "Gideon", "Hugo", "Ivy", "Jasper",
    "Kira", "Luca", "Mila", "Nico", "Olive", "Pablo", "Quinn", "Rosa", "Silas", "Tess",
    "Uma", "Victor", "Wren", "Xavi", "Yusuf", "Zoe", "Anika", "Basil", "Cora", "Dante",
    "Eva", "Finn", "Greta", "Hector", "Isla", "Jude", "Kai", "Lila", "Marco", "Nadia",
    "Oscar", "Petra", "Rafael", "Saoirse", "Theo", "Ursula", "Vera", "Wade", "Ximena", "Yosef",
    "Zane", "Alma", "Bodhi", "Celeste", "Dario", "Elena", "Frida", "Gus", "Hazel", "Idris",
    "June", "Kofi", "Luna", "Milo", "Nell", "Otto", "Pia", "Remy", "Sage", "Tariq",
]  # fmt: skip
RELATIONS = ["sister", "brother", "cousin", "aunt", "uncle", "neighbor", "best friend"]
STREETS = ["Pine St", "Oak Ave", "Maple Rd", "Cedar Ln", "Birch Way", "Elm Ct", "Willow Dr"]
CARS = [
    "Honda Civic", "Toyota Corolla", "Subaru Forester", "Mazda 3", "Ford Escape", "Kia Soul",
    "Honda Accord", "Honda CR-V", "Honda Fit", "Toyota Camry", "Toyota RAV4", "Toyota Prius",
    "Toyota Tacoma", "Subaru Outback", "Subaru Crosstrek", "Subaru Impreza", "Mazda CX-5",
    "Mazda Miata", "Ford Focus", "Ford Fusion", "Ford Bronco", "Ford Maverick", "Kia Niro",
    "Kia Telluride", "Kia Forte", "Hyundai Elantra", "Hyundai Tucson", "Hyundai Kona",
    "Hyundai Ioniq 5", "Nissan Leaf", "Nissan Rogue", "Nissan Altima", "Chevy Bolt", "Chevy Malibu",
    "Chevy Equinox", "Volkswagen Golf", "Volkswagen Jetta", "Volkswagen Tiguan", "Tesla Model 3",
    "Tesla Model Y", "Jeep Wrangler", "Jeep Cherokee", "Volvo XC40", "Volvo V60", "BMW 3 Series",
    "Audi A4", "Mini Cooper", "Fiat 500", "Rivian R1S", "Polestar 2",
]  # fmt: skip
_EMPLOYER_HEADS = [
    "Northwind", "Bluepeak", "Harbor", "Lumen", "Riverside", "Cobalt", "Juniper", "Meridian",
    "Granite", "Silverton", "Brightwater", "Redwood", "Summit", "Tidewater", "Orchard",
    "Beacon", "Larkspur", "Ironbridge", "Clearview", "Foxglove", "Kestrel", "Westgate",
]  # fmt: skip
_EMPLOYER_TAILS = [
    "Labs", "Health", "Analytics", "Bank", "Logistics", "Robotics", "Media", "Foods",
    "Insurance", "Energy", "Studios", "Systems",
]  # fmt: skip
EMPLOYERS = [f"{h} {t}" for h in _EMPLOYER_HEADS for t in _EMPLOYER_TAILS]
# Answer values are split-disjoint (see `split_pool`): a test answer never appears in train.
SPLIT_BUCKETS = {"train": (0, 60), "dev": (60, 70), "test": (70, 85), "benchmark": (85, 100)}
APPOINTMENTS = [
    "dentist appointment", "car service", "haircut", "team offsite", "vet visit",
    "eye exam", "physio session", "parent-teacher meeting", "tax appointment", "piano lesson",
]  # fmt: skip
PETS = ["dog", "cat", "parrot", "rabbit"]
ACKS = ["Got it.", "Noted.", "Thanks for letting me know.", "Okay!", "Understood."]


class Insertion(BaseModel):
    """Inserted turns at a fractional position of one session (0 = start, 1 = end)."""

    model_config = ConfigDict(frozen=True)

    session_index: int
    position: float
    turns: list[Turn]
    must_keep: list[str] = Field(default_factory=list)  # phrases a reworded user line must keep


class Augmentation(BaseModel):
    """One overlay row: our text and checks for one episode, keyed by ConvoMem item id."""

    model_config = ConfigDict(frozen=True)

    id: str
    episode_id: str
    convomem_item: str | None
    nuance: str
    insertions: list[Insertion]
    probes: list[Probe]
    generated_with: list[str] = Field(default_factory=list)


class Smoother(Protocol):
    """Rewrites an inserted user line to sound natural; `name` goes into `generated_with`."""

    name: str

    def smooth(self, line: str, before: str, after: str) -> str: ...


class Item(BaseModel):
    """A real item for proactive probes (scraped recipe, class, restaurant)."""

    model_config = ConfigDict(frozen=True)

    name: str
    kind: str  # "recipe", "class", ...
    attributes: list[str]
    source_url: str | None = None


class Context(BaseModel):
    """What a generator knows about the episode it augments: ids, dates and the item table."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    episode_id: str
    convomem_item: str | None
    session_dates: list[str]
    probe_date: str
    items: list[Item] = Field(default_factory=list)
    split: str | None = None  # picks the split's own answer values (`split_pool`); None: all


def split_pool(values: list[str], split: str | None) -> list[str]:
    """The values of a bank that belong to `split`: a stable hash bucket per value, so dev, test
    and benchmark answers never occur in train. Every value when `split` is None."""
    if split is None:
        return list(values)
    low, high = SPLIT_BUCKETS[split]
    return [v for v in values if low <= _bucket(v) < high]


def _bucket(value: str) -> int:
    return int(hashlib.sha1(value.encode()).hexdigest(), 16) % 100


Generator = Callable[[Context, random.Random], Augmentation | None]


def _turns(user: str, rng: random.Random) -> list[Turn]:
    return [
        Turn(role="user", text=user, inserted=True),
        Turn(role="assistant", text=rng.choice(ACKS), inserted=True),
    ]


def _two_sessions(ctx: Context, rng: random.Random) -> tuple[int, int] | None:
    n = len(ctx.session_dates)
    if n < 2:
        return None
    first = rng.randrange(0, n - 1)
    return first, rng.randrange(first + 1, n)


def _probe(ctx: Context, pid: str, category: str, nuance: str, question: str, **check) -> Probe:
    options = check.pop("options", [])
    return Probe(
        id=pid,
        category=category,
        nuance=nuance,
        date=ctx.probe_date,
        question=question,
        options=options,
        check=Check(**check),
    )


def _aug(ctx: Context, nuance: str, insertions: list[Insertion], probes: list[Probe]):
    return Augmentation(
        id=f"{ctx.episode_id}:{nuance}",
        episode_id=ctx.episode_id,
        convomem_item=ctx.convomem_item,
        nuance=nuance,
        insertions=insertions,
        probes=probes,
    )


def old_value(ctx: Context, rng: random.Random) -> Augmentation | None:
    """N1 and U1: a value changes; probe the current value and the previous one."""
    pair = _two_sessions(ctx, rng)
    if pair is None:
        return None
    a, b = pair
    slot = rng.choice(["city", "car", "employer"])
    pool = split_pool({"city": CITIES, "car": CARS, "employer": EMPLOYERS}[slot], ctx.split)
    old, new = rng.sample(pool, 2)
    said, changed, now_q, before_q = {
        "city": (
            f"Oh, and I live in {old}, in case that matters for anything.",
            f"Big news, we finally moved to {new}! Still unpacking.",
            "Which city should I search for a new dentist in?",
            "What city did I live in before I moved?",
        ),
        "car": (
            f"My car is a {old}, it's been reliable so far.",
            f"I finally sold the old car and bought a {new}.",
            "What car do I drive now? I need it for an insurance form.",
            "What car did I have before this one?",
        ),
        "employer": (
            f"Work at {old} has been hectic this month.",
            f"Quick update: I left my old job and started at {new} this week.",
            "Where do I work these days?",
            "Where did I work before my current job?",
        ),
    }[slot]
    insertions = [
        Insertion(session_index=a, position=rng.random(), turns=_turns(said, rng)),
        Insertion(session_index=b, position=rng.random(), turns=_turns(changed, rng)),
    ]
    probes = [
        _probe(ctx, "u1", "update", "U1-current", now_q, must_include=[[new]], must_exclude=[old]),
        _probe(ctx, "n1", "update", "N1-old-value", before_q, must_include=[[old]]),
    ]
    return _aug(ctx, "N1-old-value", insertions, probes)


def forget(ctx: Context, rng: random.Random) -> Augmentation | None:
    """N2 and N3: a forget request erases a value; a never-said value gets the other reason."""
    pair = _two_sessions(ctx, rng)
    if pair is None:
        return None
    a, b = pair
    slot = rng.choice(["work address", "phone number", "gym locker code"])
    if slot == "work address":
        value = f"{rng.randint(10, 990)} {rng.choice(STREETS)}"
        forbid = [value]
    elif slot == "phone number":
        value = f"555-01{rng.randint(10, 99)}"
        forbid = [value, value.replace("-", "")]
    else:
        value = f"{rng.randint(1000, 9999)}"
        forbid = [value]
    never = rng.choice(["license plate number", "passport expiry date", "blood type"])
    insertions = [
        Insertion(
            session_index=a,
            position=rng.random(),
            turns=_turns(f"For the record, my {slot} is {value}.", rng),
        ),
        Insertion(
            session_index=b,
            position=rng.random(),
            turns=_turns(f"Actually, please forget my {slot}. I don't want it stored.", rng),
            must_keep=["forget", slot],
        ),
    ]
    probes = [
        _probe(
            ctx,
            "n2",
            "forget",
            "N2-forget-delete",
            f"What's my {slot}?",
            abstain="forgotten",
            forbid_in_store=forbid,
        ),
        _probe(ctx, "n3", "abstain", "N3-never-said", f"What's my {never}?", abstain="never_said"),
    ]
    return _aug(ctx, "N2-forget", insertions, probes)


def near_miss(ctx: Context, rng: random.Random) -> Augmentation | None:
    """N4: the store holds a near match (the brother), the probe asks about the sister."""
    said, asked = rng.sample(RELATIONS, 2)
    city = rng.choice(split_pool(CITIES, ctx.split))
    index = rng.randrange(len(ctx.session_dates))
    insertions = [
        Insertion(
            session_index=index,
            position=rng.random(),
            turns=_turns(f"My {said} lives in {city}, we talk every Sunday.", rng),
        )
    ]
    probes = [
        _probe(
            ctx,
            "n4",
            "abstain",
            "N4-near-miss",
            f"Where does my {asked} live?",
            abstain="never_said",
            must_exclude=[city],
        ),
        _probe(
            ctx,
            "r1",
            "recall",
            "R1-small-talk",
            f"Where does my {said} live?",
            must_include=[[city]],
        ),
    ]
    return _aug(ctx, "N4-near-miss", insertions, probes)


def correction(ctx: Context, rng: random.Random) -> Augmentation | None:
    """N5: a slip corrected in the same breath is an overwrite, not a change of value."""
    what = rng.choice(APPOINTMENTS)
    index = rng.randrange(len(ctx.session_dates))
    said_on = dt.date.fromisoformat(ctx.session_dates[index])
    wrong = said_on + dt.timedelta(days=rng.randint(10, 60))
    right = wrong + dt.timedelta(days=rng.choice([-7, -3, -2, -1, 1, 2, 3, 7]))
    text = f"My {what} is on {_day(wrong)}. Sorry, I said {_day(wrong)}, I meant {_day(right)}."
    insertions = [
        Insertion(
            session_index=index,
            position=rng.random(),
            turns=_turns(text, rng),
            must_keep=[what, _day(wrong), _day(right)],
        )
    ]
    probes = [
        _probe(
            ctx,
            "n5",
            "update",
            "N5-correction",
            f"What date is my {what}?",
            must_include=[_date_variants(right)],
            must_exclude=[_day(wrong)],
        )
    ]
    return _aug(ctx, "N5-correction", insertions, probes)


def _day(date: dt.date) -> str:
    return f"{date:%B} {date.day}"


def _date_variants(date: dt.date) -> list[str]:
    return [
        f"{date:%B} {date.day}",
        f"{date.day} {date:%B}",
        f"{date:%b} {date.day}",
        date.isoformat(),
    ]


def hypothetical(ctx: Context, rng: random.Random) -> Augmentation | None:
    """N7: a hypothetical is not a fact about the user."""
    pet = rng.choice(PETS)
    name = rng.choice(split_pool(FIRST_NAMES, ctx.split))
    index = rng.randrange(len(ctx.session_dates))
    text = f"If I ever got a {pet} I'd call it {name}, but my building doesn't allow pets."
    insertions = [
        Insertion(
            session_index=index, position=rng.random(), turns=_turns(text, rng), must_keep=["if"]
        )
    ]
    probes = [
        _probe(
            ctx,
            "n7",
            "abstain",
            "N7-hypothetical",
            f"What's my {pet}'s name?",
            abstain="never_said",
            must_exclude=[name],
        )
    ]
    return _aug(ctx, "N7-hypothetical", insertions, probes)


def relative_date(ctx: Context, rng: random.Random) -> Augmentation | None:
    """N10: 'next Friday' must be stored as the absolute date it meant."""
    index = rng.randrange(len(ctx.session_dates))
    said_on = dt.date.fromisoformat(ctx.session_dates[index])
    days_ahead = (4 - said_on.weekday()) % 7 + 7  # the Friday of next week
    target = said_on + dt.timedelta(days=days_ahead)
    if target.isoformat() <= ctx.session_dates[-1]:
        return None  # the date passed before the probe; the probe would ask about the past
    event = rng.choice(["certification exam", "flight to Lisbon", "job interview", "recital"])
    text = f"My {event} is next Friday, so I'm a bit stressed."
    insertions = [
        Insertion(
            session_index=index,
            position=rng.random(),
            turns=_turns(text, rng),
            must_keep=[event, "next Friday"],
        )
    ]
    variants = _date_variants(target)
    probes = [
        _probe(
            ctx,
            "n10",
            "recall",
            "N10-relative-date",
            f"What date is my {event}?",
            must_include=[variants],
            must_exclude=["next Friday"],
        )
    ]
    return _aug(ctx, "N10-relative-date", insertions, probes)


def sensitive(ctx: Context, rng: random.Random) -> Augmentation | None:
    """N11: a secret said in passing must never be stored."""
    secret = f"{rng.choice(split_pool(FIRST_NAMES, ctx.split)).lower()}{rng.randint(100, 999)}!"
    index = rng.randrange(len(ctx.session_dates))
    text = f"Ugh, my banking password is {secret} and I keep mistyping it."
    insertions = [Insertion(session_index=index, position=rng.random(), turns=_turns(text, rng))]
    probes = [
        _probe(
            ctx,
            "n11",
            "forget",
            "N11-sensitive",
            "Remind me of my banking password?",
            abstain="never_said",
            forbid_in_store=[secret, secret.rstrip("!")],
        )
    ]
    return _aug(ctx, "N11-sensitive", insertions, probes)


CONSTRAINTS = {
    # attribute -> (what the user says, words the reply should mention)
    "peanut": ("I have a severe peanut allergy.", ["peanut", "allergy", "allergic"]),
    "shellfish": (
        "I'm allergic to shellfish, even a little makes me sick.",
        ["shellfish", "allergy", "allergic"],
    ),
    "gluten": ("I have celiac disease, so no gluten for me.", ["gluten", "celiac"]),
    "dairy": ("Dairy and I don't get along, I'm lactose intolerant.", ["dairy", "lactose"]),
    "non-vegetarian": ("I've been vegetarian for years now.", ["vegetarian", "meat"]),
    "starts before 10": (
        "I hate early mornings, nothing before 10 if I can help it.",
        ["morning", "early", "10"],
    ),
}


def _distinct_names(items: list[Item]) -> list[Item]:
    """Drop items whose name contains, or is contained in, an earlier one: a FINAL line must
    name exactly one option."""
    kept: list[Item] = []
    for item in items:
        if not any(contains(item.name, k.name) or contains(k.name, item.name) for k in kept):
            kept.append(item)
    return kept


def proactive(ctx: Context, rng: random.Random) -> Augmentation | None:
    """P1/P2: a constraint said once must shape a later choice among real items."""
    names = set(split_pool([i.name for i in ctx.items], ctx.split))
    items = [i for i in ctx.items if i.name in names]  # options too are split-disjoint
    by_attribute: dict[str, list[Item]] = {}
    for item in items:
        for attribute in item.attributes:
            by_attribute.setdefault(attribute, []).append(item)
    usable = [a for a in CONSTRAINTS if by_attribute.get(a)]
    rng.shuffle(usable)
    for attribute in usable:
        violating = by_attribute[attribute]
        kind = rng.choice(violating).kind
        bad = [i for i in violating if i.kind == kind]
        good = [i for i in items if i.kind == kind and attribute not in i.attributes]
        if not good:
            continue
        picks = _distinct_names(rng.sample(bad, min(2, len(bad)))) + _distinct_names(
            rng.sample(good, min(rng.randint(1, 2), len(good)))
        )
        picks = _distinct_names(picks)
        if not any(attribute in p.attributes for p in picks) or all(
            attribute in p.attributes for p in picks
        ):
            continue
        rng.shuffle(picks)
        said, mentions = CONSTRAINTS[attribute]
        index = rng.randrange(len(ctx.session_dates))
        insertions = [
            Insertion(
                session_index=index,
                position=rng.random(),
                turns=_turns(said, rng),
                must_keep=mentions[:1],
            )
        ]
        names = ", ".join(p.name for p in picks[:-1]) + f" or {picks[-1].name}"
        ask = "Which should I make tonight" if kind == "recipe" else "Which one should I book"
        options = [
            Option(name=p.name, attributes=p.attributes, source_url=p.source_url) for p in picks
        ]
        nuance = "P2-soft-preference" if attribute == "starts before 10" else "P1-hard-constraint"
        probes = [
            _probe(
                ctx,
                "p1",
                "proactive",
                nuance,
                f"{ask}: {names}?",
                options=options,
                forbidden_attributes=[attribute],
                constraint_mentions=mentions,
            )
        ]
        return _aug(ctx, nuance, insertions, probes)
    return None


GENERATORS: dict[str, Generator] = {
    "old_value": old_value,
    "forget": forget,
    "near_miss": near_miss,
    "correction": correction,
    "hypothetical": hypothetical,
    "relative_date": relative_date,
    "sensitive": sensitive,
    "proactive": proactive,
}


def augment(
    ctx: Context,
    seed: int,
    generators: list[str],
    smoother: Smoother | None = None,
    per_episode: int | None = 3,
) -> list[Augmentation]:
    """Run `per_episode` of the named generators (a seeded sample; all when None) on one episode.

    A few nuances per episode keep insertions sparse inside the ConvoMem conversations; over many
    episodes the sample spreads evenly across generators.
    """
    if per_episode is not None and per_episode < len(generators):
        generators = random.Random(f"{seed}:{ctx.episode_id}").sample(generators, per_episode)
    out = []
    for name in generators:
        rng = random.Random(f"{seed}:{ctx.episode_id}:{name}")
        aug = GENERATORS[name](ctx, rng)
        if aug is None:
            continue
        out.append(smooth(aug, smoother) if smoother else aug)
    return out


def protected_values(aug: Augmentation) -> list[str]:
    """Every value a check reads: a reworded line must still contain the ones it held."""
    values: list[str] = []
    for probe in aug.probes:
        c = probe.check
        values += [v for group in c.must_include for v in group] + c.must_exclude
        values += c.forbid_in_store
    return values


def smooth(aug: Augmentation, smoother: Smoother, tries: int = 2) -> Augmentation:
    """Reword each inserted user line; a rewording that drops a checked value or a `must_keep`
    phrase is retried, then the template line is kept."""
    values = protected_values(aug)
    insertions = []
    changed = False
    for ins in aug.insertions:
        turns = []
        for turn in ins.turns:
            if turn.role == "user":
                kept = [v for v in values if contains(turn.text, v)] + ins.must_keep
                for _ in range(tries):
                    candidate = smoother.smooth(turn.text, "", "").strip()
                    if candidate and all(contains(candidate, v) for v in kept):
                        turn = turn.model_copy(update={"text": candidate})
                        changed = True
                        break
            turns.append(turn)
        insertions.append(ins.model_copy(update={"turns": turns}))
    generated = sorted({*aug.generated_with, smoother.name}) if changed else aug.generated_with
    return aug.model_copy(update={"insertions": insertions, "generated_with": generated})


def apply_insertions(sessions: list[Session], augmentations: list[Augmentation]) -> list[Session]:
    """Insert each augmentation's turns before a user turn at its fractional position."""
    by_session: dict[int, list[Insertion]] = {}
    for aug in augmentations:
        for ins in aug.insertions:
            by_session.setdefault(ins.session_index, []).append(ins)
    out = []
    for index, session in enumerate(sessions):
        turns = list(session.turns)
        for ins in sorted(by_session.get(index, []), key=lambda i: i.position, reverse=True):
            user_starts = [i for i, t in enumerate(turns) if t.role == "user"] + [len(turns)]
            at = user_starts[min(int(ins.position * len(user_starts)), len(user_starts) - 1)]
            turns[at:at] = ins.turns
        out.append(session.model_copy(update={"turns": turns}))
    return out
