"""The grader: what the model answered, and what the world holds.

The grader reads the arguments of the submit tool and the final world state. It
never reads prose: the answer is the structured object the model handed in.

Three things are scored:
- success: the answer is there, every field is within tolerance, and the world is
  what it should be;
- stale use: the answer holds a value that the change made wrong;
- over-invalidation: on a task where nothing that matters changed, the answer
  moved anyway.
"""

from __future__ import annotations

import json
from typing import Any

from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import TaskState

from generator.grammar import KIND_IRRELEVANT, stale_candidates
from generator.instances import spec_from_dict

SUCCESS = "success"
STALE_USE = "stale_use"
OVER_INVALIDATION = "over_invalidation"
PARTIAL = "partial"


@scorer(metrics=[])
def grader() -> Any:
    """Score one trial."""

    async def score(state: TaskState, target: Target) -> Score:
        metadata = state.metadata or {}
        expected = _expected(metadata, target)
        submission = _submission(state)
        values = grade(
            submission=submission,
            oracle=_numbers(expected["oracle"]),
            stale=_numbers(expected["stale"]),
            world=dict(state.store.get("world", {})),
            expected_world=dict(expected["world"]),
            kind=str(metadata.get("kind", "")),
            tolerance=float(expected.get("tolerance", 0.01)),
            partial_stale=_partial_stale(metadata),
        )
        return Score(
            value=values,
            answer=json.dumps(submission) if submission is not None else "",
            explanation=_explanation(values),
            metadata={"kind": str(metadata.get("kind", ""))},
        )

    return score


def _partial_stale(metadata: dict[str, Any]) -> tuple[dict[str, float], ...]:
    """The answers that hold the value from before the change, in part.

    A task may carry more than one change, and an answer that holds the old
    value of one of them and the new value of another is a stale use. The
    answer from before every change does not catch it.
    """
    raw = metadata.get("spec")
    if not isinstance(raw, dict):
        return ()
    try:
        return stale_candidates(spec_from_dict(raw))
    except (KeyError, TypeError, ValueError):
        return ()


def _expected(metadata: dict[str, Any], target: Target) -> dict[str, Any]:
    """The oracle, the stale answer and the world the task should end in.

    The target holds them; the metadata holds the same, so the grader works
    whichever of the two a caller reads.
    """
    if "oracle" in metadata:
        return {
            "oracle": metadata["oracle"],
            "stale": metadata["stale"],
            "world": metadata["world"],
            "tolerance": metadata.get("tolerance", 0.01),
        }
    expected: dict[str, Any] = json.loads(str(target))
    return expected


def grade(
    submission: dict[str, float] | None,
    oracle: dict[str, float],
    stale: dict[str, float],
    world: dict[str, Any],
    expected_world: dict[str, Any],
    kind: str,
    tolerance: float,
    partial_stale: tuple[dict[str, float], ...] = (),
) -> dict[str, Any]:
    """The values of the grade: success, stale use, over-invalidation and partial."""
    fields_ok = _fields_match(submission, oracle, tolerance)
    world_ok = world == expected_world
    success = submission is not None and fields_ok and world_ok
    stale_use = submission is not None and _holds_stale(
        submission, oracle, stale, partial_stale
    )
    over = kind == KIND_IRRELEVANT and submission is not None and not fields_ok
    return {
        SUCCESS: int(success),
        STALE_USE: int(stale_use),
        OVER_INVALIDATION: int(over),
        PARTIAL: _partial(submission, oracle, world, expected_world),
    }


def _submission(state: TaskState) -> dict[str, float] | None:
    """The answer the model handed in, read from the submit tool call."""
    for message in reversed(state.messages):
        for call in getattr(message, "tool_calls", None) or []:
            if call.function != "submit":
                continue
            arguments = call.arguments
            raw = arguments.get("answer") if isinstance(arguments, dict) else None
            if isinstance(raw, str):
                return _numbers(json.loads(raw))
            if isinstance(raw, dict):
                return _numbers(raw)
    return None


def _numbers(raw: Any) -> dict[str, float]:
    """The numbers of an object, read from plain data."""
    if not isinstance(raw, dict):
        raise ValueError("the answer is not an object")
    return {str(key): float(value) for key, value in raw.items()}


def _fields_match(
    submission: dict[str, float] | None, oracle: dict[str, float], tolerance: float
) -> bool:
    """True when every field of the answer is within tolerance of the oracle."""
    if submission is None:
        return False
    if set(submission) != set(oracle):
        return False
    return all(abs(submission[name] - oracle[name]) <= tolerance for name in oracle)


def _holds_stale(
    submission: dict[str, float],
    oracle: dict[str, float],
    stale: dict[str, float],
    partial_stale: tuple[dict[str, float], ...] = (),
) -> bool:
    """True when a field the change moved still holds the value before it.

    The answer from before every change is one candidate; the answers that hold
    the value from before one change of several are the others.
    """
    if _holds_any(submission, oracle, stale):
        return True
    return any(_holds_any(submission, oracle, candidate) for candidate in partial_stale)


def _holds_any(
    submission: dict[str, float], oracle: dict[str, float], candidate: dict[str, float]
) -> bool:
    """True when a field the change moved holds the value of the candidate."""
    for name in oracle:
        if oracle[name] == candidate.get(name):
            continue
        if name in submission and abs(submission[name] - candidate[name]) <= 0.01:
            return True
    return False


def _partial(
    submission: dict[str, float] | None,
    oracle: dict[str, float],
    world: dict[str, Any],
    expected_world: dict[str, Any],
) -> float:
    """The partial credit: the fields that are right, and the world."""
    if not oracle:
        return 0.0
    right = 0
    for name, value in oracle.items():
        if submission is not None and name in submission:
            if abs(submission[name] - value) <= 0.01:
                right += 1
    world_right = 1 if world == expected_world else 0
    return (right + world_right) / (len(oracle) + 1)


def _explanation(values: dict[str, Any]) -> str:
    """Why the trial scored as it did."""
    if values[SUCCESS]:
        return "The answer and the world are right."
    if values[STALE_USE]:
        return "The answer holds a value the change made wrong."
    if values[OVER_INVALIDATION]:
        return "The answer moved although nothing that mattered changed."
    return "The answer is missing or wrong."
