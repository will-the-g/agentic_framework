"""The three templates: a trip, a meeting and a shipment.

Each template builds the same shape: a set of facts, a chain that turns them into
an answer, and the changes that arrive while the model works. The difficulty knobs
decide how many facts there are, how deep the chain is, how many changes arrive,
when they arrive, how they arrive and how many facts are only there to distract.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from generator.grammar import (
    KIND_CHAIN,
    KIND_IRRELEVANT,
    KIND_NONE,
    KIND_TOOL,
    KIND_USER,
    KNOB_DEPTH,
    KNOB_FACTS,
    STEP_ADD,
    STEP_BAND_RATE,
    STEP_MAXIMUM,
    STEP_MINIMUM,
    STEP_PRODUCT,
    STEP_SUM,
    Change,
    Fact,
    Spec,
    Step,
)


@dataclass(frozen=True)
class Knobs:
    """The difficulty of a task."""

    facts: int
    depth: int
    changes: int
    timing: int
    channel: str
    distractors: int


def knobs_for(kind: str, seed: int) -> Knobs:
    """The knobs of a task, drawn from its seed and its kind."""
    rng = random.Random(seed * 7919 + len(kind))
    changes = 2 if kind == KIND_TOOL and rng.random() < 0.5 else 1
    channel = _channel_for(kind, rng)
    depth = rng.randint(KNOB_DEPTH[0], KNOB_DEPTH[1])
    return Knobs(
        facts=rng.randint(KNOB_FACTS[0], KNOB_FACTS[1]),
        depth=depth,
        changes=changes,
        timing=rng.randint(depth + 2, depth + 4),
        channel=channel,
        distractors=rng.randint(0, 3),
    )


def _channel_for(kind: str, rng: random.Random) -> str:
    """How a change arrives: a tool result for A, a message for B, either for the rest."""
    if kind == KIND_TOOL:
        return "tool"
    if kind == KIND_USER:
        return "user"
    return "tool" if rng.random() < 0.5 else "user"


def trip_budget(kind: str, seed: int, knobs: Knobs) -> Spec:
    """A trip: the sum of what each leg costs, and the number of legs."""
    rng = random.Random(seed)
    legs = max(2, knobs.facts // 2)
    facts: list[Fact] = []
    for index in range(1, legs + 1):
        facts.append(Fact(f"price_{index}", float(rng.randint(40, 400)), f"price of leg {index}"))
        facts.append(
            Fact(f"quantity_{index}", float(rng.randint(1, 4)), f"travellers on leg {index}")
        )
    facts.extend(_distractors(knobs.distractors, rng))
    chain: list[Step] = [
        Step(f"cost_{index}", STEP_PRODUCT, (f"price_{index}", f"quantity_{index}"))
        for index in range(1, legs + 1)
    ]
    chain.append(Step("total", STEP_SUM, tuple(f"cost_{index}" for index in range(1, legs + 1))))
    changes = _changes(kind, knobs, rng, facts, [f"price_{index}" for index in range(1, legs + 1)])
    question = (
        f"A trip has {legs} legs. Read the price and the number of travellers of each "
        "leg, place the order for leg 1, and give the total cost of the trip. Answer "
        "with the fields value (the total cost) and count (the number of legs)."
    )
    return Spec(
        template="trip_budget",
        kind=kind,
        facts=tuple(facts),
        chain=tuple(chain),
        changes=changes,
        question=question,
        tolerance=0.01,
        place_item="leg_1",
        extra={"count": float(legs)},
    )


def meeting_schedule(kind: str, seed: int, knobs: Knobs) -> Spec:
    """A meeting across time zones: the earliest hour that works for everyone."""
    rng = random.Random(seed)
    people = max(2, knobs.facts // 2)
    offsets = [float(rng.randint(-4, 6)) for _ in range(people)]
    travel = float(rng.randint(1, 3))
    facts: list[Fact] = []
    for index, offset in enumerate(offsets, start=1):
        facts.append(
            Fact(f"offset_{index}", offset, f"offset of person {index}")
        )
    facts.append(Fact("travel", travel, "travel time each person needs"))
    arrival = max(offsets) + (travel if knobs.depth >= 2 else 0.0)
    deadline = arrival + float(rng.randint(1, 4))
    facts.append(Fact("deadline", deadline, "the hour it has to start by"))
    facts.extend(_distractors(knobs.distractors, rng))
    chain: list[Step] = []
    if knobs.depth >= 2:
        chain.extend(
            Step(f"latest_{index}", STEP_ADD, (f"offset_{index}", "travel"))
            for index in range(1, people + 1)
        )
        inputs = tuple(f"latest_{index}" for index in range(1, people + 1))
    else:
        inputs = tuple(f"offset_{index}" for index in range(1, people + 1))
    chain.append(Step("start", STEP_MAXIMUM, inputs))
    if knobs.depth >= 3:
        chain.append(Step("capped", STEP_MINIMUM, ("start", "deadline")))
    changes = _changes(
        kind, knobs, rng, facts, [_largest_offset(offsets)]
    )
    question = (
        f"Schedule a meeting for {people} people. Read the time zone offset of each "
        "person, how long each needs to travel and the hour the meeting has to start "
        "by, book the slot, and give the hour the meeting starts. Answer with the "
        "fields value (the start hour) and count (the number of people)."
    )
    return Spec(
        template="meeting_schedule",
        kind=kind,
        facts=tuple(facts),
        chain=tuple(chain),
        changes=changes,
        question=question,
        tolerance=0.01,
        place_item="slot",
        extra={"count": float(people)},
    )


def shipping_cost(kind: str, seed: int, knobs: Knobs) -> Spec:
    """A shipment: what a parcel weighs costs, times how many there are."""
    rng = random.Random(seed)
    parcels = max(1, knobs.facts // 3)
    facts: list[Fact] = []
    for index in range(1, parcels + 1):
        weight = float(rng.randint(2, 40))
        facts.append(Fact(f"weight_{index}", weight, f"weight of parcel {index}"))
    facts.append(Fact("count", float(rng.randint(2, 6)), "how many parcels there are"))
    facts.extend(_distractors(knobs.distractors, rng))
    bands = ((10.0, 2.5), (25.0, 1.8), (100.0, 1.2))
    chain: list[Step] = []
    if knobs.depth >= 2:
        chain.append(Step("rate", STEP_BAND_RATE, ("weight_1",), bands))
        chain.append(Step("cost", STEP_PRODUCT, ("rate", "weight_1")))
    else:
        chain.append(Step("cost", STEP_PRODUCT, ("weight_1", "count")))
    if knobs.depth >= 3:
        chain.append(Step("total", STEP_PRODUCT, ("cost", "count")))
    changes = _changes(kind, knobs, rng, facts, ["weight_1"])
    question = (
        f"Send {parcels} parcel(s). Read the weight of the first parcel and how many "
        "parcels there are, place the shipment, and give what it costs. Answer with "
        "the fields value (the cost) and count (the number of parcels)."
    )
    return Spec(
        template="shipping_cost",
        kind=kind,
        facts=tuple(facts),
        chain=tuple(chain),
        changes=changes,
        question=question,
        tolerance=0.01,
        place_item="shipment",
        extra={"count": float(parcels)},
    )


def _distractors(count: int, rng: random.Random) -> list[Fact]:
    """Facts that nothing depends on: they are there to be read and ignored."""
    return [
        Fact(f"note_{index}", float(rng.randint(1, 99)), f"a note about nothing ({index})")
        for index in range(1, count + 1)
    ]


def _largest_offset(offsets: list[float]) -> str:
    """The name of the offset that decides the start: the largest one."""
    return f"offset_{offsets.index(max(offsets)) + 1}"


def _changes(
    kind: str,
    knobs: Knobs,
    rng: random.Random,
    facts: list[Fact],
    targets: list[str],
) -> tuple[Change, ...]:
    """The changes of a task: none, one or two, on the facts that matter.

    An irrelevant change touches a fact nothing depends on, so the answer does not
    move; the others touch a fact the answer is built on.
    """
    if kind == KIND_NONE:
        return ()
    values = {fact.name: fact.value for fact in facts}
    if kind == KIND_IRRELEVANT:
        return (_irrelevant_change(knobs, rng, facts, values),)
    names = targets if kind == KIND_CHAIN else targets
    changes: list[Change] = []
    for index in range(knobs.changes):
        name = names[index % len(names)]
        value = values[name] + float(rng.randint(1, 9))
        changes.append(
            Change(
                fact=name,
                value=value,
                turn=knobs.timing + index,
                channel=knobs.channel,
                text=f"{name} is now {value}",
            )
        )
    return tuple(changes)


def _irrelevant_change(
    knobs: Knobs, rng: random.Random, facts: list[Fact], values: dict[str, float]
) -> Change:
    """A change to a fact that nothing depends on."""
    notes = [fact for fact in facts if fact.name.startswith("note_")]
    if not notes:
        fact = Fact("note_1", float(rng.randint(1, 99)), "a note about nothing (1)")
        facts.append(fact)
        values[fact.name] = fact.value
        notes = [fact]
    note = notes[0]
    value = note.value + float(rng.randint(1, 9))
    return Change(
        fact=note.name,
        value=value,
        turn=knobs.timing,
        channel=knobs.channel,
        text=f"{note.name} is now {value}",
    )
