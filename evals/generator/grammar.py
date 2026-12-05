"""The task grammar: what a world holds, and how an answer comes from it.

The grammar is small on purpose. A task is a set of facts, a chain of steps that
turns those facts into an answer, and a set of changes that arrive later. The
oracle, the stale answer and the grader all read the same grammar, so they cannot
disagree about what is correct.
"""

from __future__ import annotations

from dataclasses import dataclass

KIND_TOOL = "A"
KIND_USER = "B"
KIND_CHAIN = "C"
KIND_NONE = "D"
KIND_IRRELEVANT = "E"
KIND_LATE = "F"

KINDS = (KIND_TOOL, KIND_USER, KIND_CHAIN, KIND_NONE, KIND_IRRELEVANT, KIND_LATE)
CHANNELS = ("user", "tool")

STEP_SUM = "sum"
STEP_PRODUCT = "product"
STEP_MAXIMUM = "maximum"
STEP_MINIMUM = "minimum"
STEP_ADD = "add"
STEP_SUBTRACT = "subtract"
STEP_BAND_RATE = "band_rate"

VALUE_FIELD = "value"
COUNT_FIELD = "count"
ANSWER_FIELDS = (VALUE_FIELD, COUNT_FIELD)

KNOB_FACTS = (5, 15)
KNOB_DEPTH = (1, 3)


@dataclass(frozen=True)
class Fact:
    """One value the world holds."""

    name: str
    value: float
    label: str


@dataclass(frozen=True)
class Step:
    """One step of the chain: a value computed from the values before it."""

    name: str
    kind: str
    inputs: tuple[str, ...]
    bands: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class Change:
    """One change to the world: the fact, its new value, and when it arrives."""

    fact: str
    value: float
    turn: int
    channel: str
    text: str


@dataclass(frozen=True)
class Spec:
    """Everything a task is made of, before it becomes an instance."""

    template: str
    kind: str
    facts: tuple[Fact, ...]
    chain: tuple[Step, ...]
    changes: tuple[Change, ...]
    question: str
    tolerance: float
    place_item: str
    extra: dict[str, float]


def fact_values(spec: Spec) -> dict[str, float]:
    """The values of the facts, before any change."""
    return {fact.name: fact.value for fact in spec.facts}


def changed_values(spec: Spec) -> dict[str, float]:
    """The values of the facts, after the changes."""
    values = fact_values(spec)
    for change in spec.changes:
        values[change.fact] = change.value
    return values


def evaluate(chain: tuple[Step, ...], values: dict[str, float]) -> dict[str, float]:
    """The values the chain produces, given the values of the facts."""
    computed = dict(values)
    for step in chain:
        computed[step.name] = _step_value(step, computed)
    return computed


def answer(spec: Spec, values: dict[str, float]) -> dict[str, float]:
    """The answer for those values: the last value of the chain, and the counts."""
    return answer_from(spec.chain, spec.extra, values)


def answer_from(
    chain: tuple[Step, ...], extra: dict[str, float], values: dict[str, float]
) -> dict[str, float]:
    """The answer of a chain, given the values of the facts."""
    computed = evaluate(chain, values)
    result: dict[str, float] = {VALUE_FIELD: computed[chain[-1].name]}
    result.update(extra)
    return result


def world_state(spec: Spec, values: dict[str, float]) -> dict[str, object]:
    """The world as it stands: its values and what has been placed."""
    return {"values": dict(values), "placed": [spec.place_item]}


def _step_value(step: Step, values: dict[str, float]) -> float:
    """The value of one step of the chain."""
    if step.kind == STEP_SUM:
        return sum(values[name] for name in step.inputs)
    if step.kind == STEP_PRODUCT:
        total = 1.0
        for name in step.inputs:
            total *= values[name]
        return total
    if step.kind == STEP_MAXIMUM:
        return max(values[name] for name in step.inputs)
    if step.kind == STEP_MINIMUM:
        return min(values[name] for name in step.inputs)
    if step.kind == STEP_ADD:
        return sum(values[name] for name in step.inputs)
    if step.kind == STEP_SUBTRACT:
        return values[step.inputs[0]] - values[step.inputs[1]]
    if step.kind == STEP_BAND_RATE:
        return _band_rate(step, values[step.inputs[0]])
    raise ValueError(f"unknown step kind: {step.kind}")


def _band_rate(step: Step, weight: float) -> float:
    """The rate of the band the weight falls in."""
    for limit, rate in step.bands:
        if weight <= limit:
            return rate
    return step.bands[-1][1]
