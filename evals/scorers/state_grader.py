"""The second grader: the state the condition kept, not the answer it gave.

The first grader asks whether the answer is right and whether the world ended in
the state it should. This one asks what the state itself says: how much of the
world it holds, whether what it holds has gone stale, and whether a later turn
could rely on it.

A condition that keeps no state scores nothing here, and that is the point: the
numbers say what the state mechanism is worth.
"""

from __future__ import annotations

from typing import Any

from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import TaskState

STATE_ENTRIES = "state_entries"
STALE_ENTRIES = "stale_entries"
COVERS = "covers"
USABLE = "usable"


@scorer(metrics=[])
def state_grader() -> Any:
    """Score the state a trial kept."""

    async def score(state: TaskState, target: Target) -> Score:
        entries: list[dict[str, Any]] = list(state.store.get("entries", []) or [])
        world: dict[str, Any] = dict(state.store.get("world", {}))
        values: dict[str, float] = dict(world.get("values", {}))
        stale = sum(1 for entry in entries if bool(entry.get("stale")))
        covers = _covers(entries, values)
        usable = 1 if entries and stale == 0 else 0
        return Score(
            value={
                STATE_ENTRIES: len(entries),
                STALE_ENTRIES: stale,
                COVERS: covers,
                USABLE: usable,
            },
            explanation=_explanation(len(entries), stale, covers),
            metadata={},
        )

    return score


def _covers(entries: list[dict[str, Any]], values: dict[str, float]) -> float:
    """The share of the values of the world that the state holds."""
    if not values:
        return 0.0
    held = _held_numbers(entries)
    found = sum(1 for value in values.values() if any(_same(value, item) for item in held))
    return found / len(values)


def _held_numbers(entries: list[dict[str, Any]]) -> list[float]:
    """The numbers the entries hold, wherever they sit in the fields."""
    numbers: list[float] = []
    for entry in entries:
        fields = entry.get("fields")
        if not isinstance(fields, dict):
            continue
        numbers.extend(_numbers(fields.get("value")))
    return numbers


def _numbers(value: Any) -> list[float]:
    """The numbers a value holds, however deep they sit."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        numbers: list[float] = []
        for item in value.values():
            numbers.extend(_numbers(item))
        return numbers
    if isinstance(value, list):
        numbers = []
        for item in value:
            numbers.extend(_numbers(item))
        return numbers
    if isinstance(value, str):
        try:
            return [float(value)]
        except ValueError:
            return []
    return []


def _same(value: float, other: float) -> bool:
    """True when two numbers are the same, within a rounding."""
    return abs(value - other) <= 0.01


def _explanation(entries: int, stale: int, covers: float) -> str:
    """Why the state scored as it did."""
    if not entries:
        return "The condition kept no state."
    if stale:
        return f"The state holds {entries} entries, {stale} of them stale."
    return f"The state holds {entries} entries and covers {covers:.0%} of the world."
