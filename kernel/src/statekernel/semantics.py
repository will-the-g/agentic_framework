"""The semantics stage: is this operation consistent with the state?

These checks run against the node as it stands after the earlier operations of the
same proposal, so an operation may refer to an entry that an earlier operation
created.
"""

from __future__ import annotations

from typing import Any

from .kinds import TASK
from .models import STAGE_SEMANTICS, Node, Operation, Rejection


def check_confirm_semantics(target: Node, operation: Operation, index: int) -> None:
    """Only a valid, stale entry can be confirmed."""
    entry = target.entries[operation.parameters["id"]]
    if entry.validity != "valid":
        raise Rejection(
            STAGE_SEMANTICS,
            "not_valid",
            f"entry {entry.id} is {entry.validity}",
            op_index=index,
            field="id",
            expected="a valid entry",
        )
    if not entry.stale:
        raise Rejection(
            STAGE_SEMANTICS,
            "not_stale",
            f"entry {entry.id} is not stale",
            op_index=index,
            field="id",
            expected="a stale entry",
        )


def check_update_semantics(
    target: Node, operation: Operation, index: int, seen: dict[tuple[int, str], Any]
) -> None:
    """An update is consistent with the proposal and with its goal."""
    entry = target.entries[operation.parameters["id"]]
    _check_contradictory(entry.id, operation.parameters["fields"], index, seen)
    if entry.kind != TASK or operation.parameters["fields"].get("status") != "done":
        return
    effective = {**entry.fields, **operation.parameters["fields"]}
    goal = target.entries.get(effective["goal_id"])
    if goal is not None and goal.fields.get("status") == "abandoned":
        raise Rejection(
            STAGE_SEMANTICS,
            "task_done_on_abandoned_goal",
            f"task {entry.id} cannot be done while goal {goal.id} is abandoned",
            op_index=index,
            field="status",
            expected="the goal to be active or completed",
        )


def check_new_task_semantics(target: Node, operation: Operation, index: int) -> None:
    """A task is not added to a goal that is closed."""
    goal = target.entries.get(operation.parameters["fields"]["goal_id"])
    if goal is None or goal.fields.get("status") not in ("completed", "abandoned"):
        return
    raise Rejection(
        STAGE_SEMANTICS,
        "task_on_closed_goal",
        f"goal {goal.id} is {goal.fields['status']} and takes no new tasks",
        op_index=index,
        field="goal_id",
        expected="a goal that is active",
    )


def _check_contradictory(
    entry_id: int, fields: dict[str, Any], index: int, seen: dict[tuple[int, str], Any]
) -> None:
    """One field of an entry may not be given two values in one proposal."""
    for key, value in fields.items():
        marker = (entry_id, key)
        if marker in seen and seen[marker] != value:
            raise Rejection(
                STAGE_SEMANTICS,
                "contradictory_update",
                f"entry {entry_id} is given two values for {key}",
                op_index=index,
                field=key,
                expected="one consistent value per field",
            )
        seen[marker] = value
