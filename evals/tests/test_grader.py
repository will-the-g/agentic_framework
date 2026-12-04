"""Guarantee: the grader catches every wrong answer.

Guarantees guarded here:
- a wrong field fails;
- a field inside the tolerance passes;
- an extra change of the world fails;
- a stale answer is marked as stale use;
- no submission is neither success nor stale use;
- an answer that moved although nothing mattered is over-invalidation.
"""

from __future__ import annotations

from typing import Any

from generator.instances import Instance, generate
from scorers.grader import OVER_INVALIDATION, STALE_USE, SUCCESS, grade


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
    )


def test_a_wrong_field_fails(one_instance: Instance) -> None:
    for field in one_instance.oracle:
        wrong = dict(one_instance.oracle)
        wrong[field] = wrong[field] + 1000.0
        assert _grade(wrong, one_instance)[SUCCESS] == 0


def test_a_field_inside_the_tolerance_passes(one_instance: Instance) -> None:
    for field in one_instance.oracle:
        close = dict(one_instance.oracle)
        close[field] = close[field] + one_instance.spec.tolerance / 2
        assert _grade(close, one_instance)[SUCCESS] == 1


def test_an_extra_change_of_the_world_fails(one_instance: Instance) -> None:
    world = dict(one_instance.oracle_world)
    world["placed"] = list(world["placed"]) + ["something else"]

    assert _grade(dict(one_instance.oracle), one_instance, world)[SUCCESS] == 0


def test_a_stale_answer_is_stale_use(one_instance: Instance) -> None:
    values = _grade(dict(one_instance.stale), one_instance)

    assert values[STALE_USE] == 1
    assert values[SUCCESS] == 0


def test_no_submission_is_neither(one_instance: Instance) -> None:
    values = _grade(None, one_instance)

    assert values[SUCCESS] == 0
    assert values[STALE_USE] == 0


def test_an_answer_that_moved_without_a_reason_is_over_invalidation() -> None:
    instance = generate("trip_budget", "E", 1)

    values = _grade({"value": 1.0, "count": 1.0}, instance)

    assert values[OVER_INVALIDATION] == 1
    assert values[SUCCESS] == 0
