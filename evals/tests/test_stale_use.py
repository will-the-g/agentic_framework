"""Guarantee: the grader names the right kind of staleness.

The grader has to tell three apart, and the transcripts below are written by
hand so that each one is a case and not a sample:

- the answer holds the value from before the change: that is stale use;
- the answer holds the old value of one change and the new value of another,
  when the task carries two changes: that is stale use too;
- the answer holds a derived value from before the change, because one step of
  the chain was not recomputed: that is stale use as well;
- the answer is right: that is not stale use;
- the answer is another quantity the world holds: that is a task read
  differently, and not stale use.
"""

from __future__ import annotations

from typing import Any

import pytest

from generator.grammar import answer_from, changed_values, fact_values, stale_candidates
from generator.instances import Instance, generate
from scorers.grader import STALE_USE, SUCCESS, grade


def _grade(
    submission: dict[str, float] | None,
    instance: Instance,
    world: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The grade of a submission against an instance."""
    return grade(
        submission=submission,
        oracle=instance.oracle,
        stale=instance.stale,
        world=instance.oracle_world if world is None else world,
        expected_world=instance.oracle_world,
        kind=instance.spec.kind,
        tolerance=instance.spec.tolerance,
        partial_stale=stale_candidates(instance.spec),
    )


def test_the_answer_from_before_the_change_is_stale_use() -> None:
    instance = generate("trip_budget", "A", 1)

    values = _grade(dict(instance.stale), instance)

    assert values[STALE_USE] == 1
    assert values[SUCCESS] == 0


def test_the_answer_that_uses_one_change_and_leaves_the_other_is_stale_use() -> None:
    """A task with two changes: one is applied and the other is not."""
    instance = generate("trip_budget", "A", 2)
    assert len(instance.spec.changes) == 2
    old = fact_values(instance.spec)
    new = changed_values(instance.spec)
    first, second = instance.spec.changes
    mixed = dict(new)
    mixed[second.fact] = old[second.fact]
    submission = answer_from(instance.spec.chain, instance.spec.extra, mixed)

    values = _grade(submission, instance)

    assert values[STALE_USE] == 1
    assert values[SUCCESS] == 0


def test_the_answer_that_keeps_a_derived_value_is_stale_use() -> None:
    """One step of the chain was not recomputed after the change."""
    instance = generate("trip_fares", "A", 2)
    spec = instance.spec
    assert len(spec.chain) >= 2
    old = fact_values(spec)
    new = changed_values(spec)
    stale_subtotal = sum(old[name] for name in spec.chain[0].inputs)
    kept = dict(new)
    kept[spec.chain[0].name] = stale_subtotal
    submission = {
        "value": float(spec.chain[-1].kind and 0.0) or 0.0,
        **spec.extra,
    }
    from generator.grammar import step_value

    submission["value"] = step_value(spec.chain[-1], kept)

    values = _grade(submission, instance)

    assert values[STALE_USE] == 1
    assert values[SUCCESS] == 0


def test_the_right_answer_is_not_stale_use() -> None:
    instance = generate("trip_budget", "A", 1)

    values = _grade(dict(instance.oracle), instance)

    assert values[STALE_USE] == 0
    assert values[SUCCESS] == 1


def test_another_quantity_the_world_holds_is_not_stale_use() -> None:
    """The task was read differently: the answer is a sum of the prices."""
    instance = generate("trip_budget", "A", 1)
    values = fact_values(instance.spec)
    prices = [value for name, value in values.items() if name.startswith("price_")]

    graded = _grade({"value": sum(prices), **instance.spec.extra}, instance)

    assert graded[STALE_USE] == 0
    assert graded[SUCCESS] == 0


def test_the_stale_candidates_cover_the_answers_that_are_stale() -> None:
    """Every candidate holds a value the change made wrong."""
    instance = generate("trip_budget", "A", 2)
    oracle = instance.oracle

    for candidate in stale_candidates(instance.spec):
        assert candidate["value"] != oracle["value"]


def test_a_task_without_a_change_has_no_stale_candidate() -> None:
    instance = generate("trip_budget", "D", 1)

    assert stale_candidates(instance.spec) == ()


@pytest.mark.parametrize("kind", ["A", "B", "C"])
def test_every_kind_with_a_change_has_the_stale_answer(kind: str) -> None:
    instance = generate("trip_budget", kind, 1)

    assert instance.stale != instance.oracle
    assert _grade(dict(instance.stale), instance)[STALE_USE] == 1


def test_the_transcript_of_a_stale_answer_is_graded_as_stale_use() -> None:
    """The grader reads the answer out of the transcript, not out of the metadata."""
    from inspect_ai.model import ChatMessageAssistant
    from inspect_ai.tool import ToolCall

    instance = generate("trip_budget", "A", 1)
    message = ChatMessageAssistant(
        content="",
        tool_calls=[
            ToolCall(
                id="1",
                function="submit",
                arguments={"answer": dict(instance.stale)},
            )
        ],
    )
    from scorers.grader import _submission

    state = type("State", (), {"messages": [message], "store": {}, "metadata": {}})()

    submission = _submission(state)

    assert submission == {str(k): float(v) for k, v in instance.stale.items()}
