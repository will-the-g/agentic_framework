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
        computed[step.name] = step_value(step, computed)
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


def stale_candidates(spec: Spec) -> tuple[dict[str, float], ...]:
    """The answers that hold the value from before the change, in part.

    Two things can be left over from before the change, and the answer from
    before every change catches neither of them:

    - a change that was not applied, when the task carries more than one. An
      answer that holds the old value of one change and the new value of
      another is a stale use.
    - a step of the chain that was not recomputed. A chain of two steps can be
      half recomputed: the step that reads the changed fact is computed again
      and the step that reads it is not.

    The candidates that hold the same answer as the world after the change or
    as the world before it are left out: the grader knows both of those.
    """
    candidates: list[dict[str, float]] = []
    candidates.extend(_unapplied(spec))
    candidates.extend(_unrecomputed(spec))
    answer = answer_from(spec.chain, spec.extra, changed_values(spec))
    before = answer_from(spec.chain, spec.extra, fact_values(spec))
    return tuple(
        candidate
        for candidate in candidates
        if candidate["value"] != answer["value"]
        and candidate["value"] != before["value"]
    )


def _unapplied(spec: Spec) -> list[dict[str, float]]:
    """The answers the world gives when the changes are applied in part."""
    old = fact_values(spec)
    new = changed_values(spec)
    candidates: list[dict[str, float]] = []
    for mask in range(1, 2 ** len(spec.changes) - 1):
        values = dict(old)
        for index, change in enumerate(spec.changes):
            if mask & (1 << index):
                values[change.fact] = new[change.fact]
        candidates.append(answer_from(spec.chain, spec.extra, values))
    return candidates


def _unrecomputed(spec: Spec) -> list[dict[str, float]]:
    """The answers of chains in which one step kept its value from before."""
    chain = spec.chain
    if len(chain) < 2:
        return []
    old = fact_values(spec)
    new = changed_values(spec)
    before = evaluate(chain, old)
    candidates: list[dict[str, float]] = []
    for index in range(len(chain) - 1):
        candidates.append(_half(chain, index, before, new, keep=index, extra=spec.extra))
        candidates.append(_half(chain, index, before, new, keep=None, extra=spec.extra))
    return candidates


def _half(
    chain: tuple[Step, ...],
    index: int,
    before: dict[str, float],
    new: dict[str, float],
    keep: int | None,
    extra: dict[str, float],
) -> dict[str, float]:
    """The answer of a chain in which one step kept its value from before.

    The step at `keep` holds the value it had before the change; every other
    step is computed from the values before it. When `keep` is nothing, the
    steps up to `index` hold their old values and the rest are computed.

    The answer is the value of the last step as the chain left it: the chain is
    not run again over the values, or the step that was kept would be computed a
    second time and lost.
    """
    values = dict(new)
    computed: dict[str, float] = {}
    for position, step in enumerate(chain):
        if keep is None and position <= index:
            computed[step.name] = before[step.name]
        elif keep is not None and position == keep:
            computed[step.name] = before[step.name]
        else:
            computed[step.name] = step_value(step, {**values, **computed})
        values.update(computed)
    return {"value": computed[chain[-1].name], **extra}


def step_value(step: Step, values: dict[str, float]) -> float:
    """The value of one step of a chain, given the values before it."""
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
