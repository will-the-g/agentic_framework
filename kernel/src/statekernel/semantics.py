"""The semantics stage: is this operation consistent with the state?

These checks run against the node as it stands after the earlier operations of the
same proposal, so an operation may refer to an entry that an earlier operation
created.
"""

from __future__ import annotations

from typing import Any

from .kinds import TASK
from .models import (
    STAGE_SEMANTICS,
    Entry,
    Node,
    Operation,
    Rejection,
    supersession_chain,
)
from .references import named_entry_ids


def check_named_entries_valid(target: Node, operation: Operation, index: int) -> None:
    """Every entry an operation names must be valid."""
    for field, entry_id in named_entry_ids(target, operation):
        entry = target.entries[entry_id]
        if entry.validity == "valid":
            continue
        raise Rejection(
            STAGE_SEMANTICS,
            "not_valid",
            _not_valid_message(target, entry),
            op_index=index,
            field=field,
            expected=_not_valid_expected(target, entry),
        )

def check_confirm_semantics(target: Node, operation: Operation, index: int) -> None:
    """Only a stale entry can be confirmed."""
    entry = target.entries[operation.parameters["id"]]
    if not entry.stale:
        raise Rejection(
            STAGE_SEMANTICS,
            "not_stale",
            f"entry {entry.id} is not stale",
            op_index=index,
            field="id",
            expected="a stale entry",
        )

def _not_valid_message(target: Node, entry: Entry) -> str:
    """Why the entry cannot be named, naming its current version when it has one."""
    if entry.validity == "retracted":
        return f"entry {entry.id} is retracted"
    current = _current_version(target, entry.id)
    if current is None:
        return f"entry {entry.id} is superseded"
    return f"entry {entry.id} is superseded; its current version is entry {current}"

def _not_valid_expected(target: Node, entry: Entry) -> str:
    """What the operation should have named instead."""
    if entry.validity == "retracted":
        return "a valid entry"
    current = _current_version(target, entry.id)
    return f"entry {current}" if current is not None else "a valid entry"

def _current_version(target: Node, entry_id: int) -> int | None:
    """The valid entry that superseded the given one, if there is one."""
    for candidate in reversed(supersession_chain(target, entry_id)):
        entry = target.entries.get(candidate)
        if entry is not None and entry.validity == "valid":
            return candidate
    return None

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
