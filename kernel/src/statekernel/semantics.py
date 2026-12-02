"""The semantics stage: is this operation consistent with the state?

These checks run against the node as it stands after the earlier operations of the
same proposal, so an operation may refer to an entry that an earlier operation
created.
"""

from __future__ import annotations

from typing import Any

from .hierarchy import delegation_entry, require_parent
from .kinds import DELEGATION, RESULT, TASK, is_framework_kind
from .models import (
    ADD_ENTRY,
    CLOSE_DELEGATION,
    DELEGATE,
    RETRACT_ENTRY,
    STAGE_SEMANTICS,
    SUBMIT_RESULT,
    UPDATE_ENTRY,
    Entry,
    Node,
    Operation,
    Rejection,
    find_partition,
    supersession_chain,
)
from .parameters import check_kind_fields
from .references import named_entry_ids


def check_framework_kind(target: Node, operation: Operation, index: int) -> None:
    """A caller may not write the entries the framework owns."""
    params = operation.parameters
    if operation.type == ADD_ENTRY:
        kind = params["kind"]
        if is_framework_kind(kind):
            raise Rejection(
                STAGE_SEMANTICS,
                "framework_kind",
                f"{kind} entries are written by the framework",
                op_index=index,
                field="kind",
                expected="a kind a caller may write",
            )
    elif operation.type == UPDATE_ENTRY:
        entry = target.entries[params["id"]]
        if is_framework_kind(entry.kind):
            raise Rejection(
                STAGE_SEMANTICS,
                "framework_kind",
                f"{entry.kind} entries are written by the framework",
                op_index=index,
                field="id",
                expected="a caller-written entry",
            )
    elif operation.type == RETRACT_ENTRY:
        entry = target.entries[params["id"]]
        if entry.kind == DELEGATION:
            raise Rejection(
                STAGE_SEMANTICS,
                "framework_kind",
                "a delegation is closed with close_delegation",
                op_index=index,
                field="id",
                expected="a caller-written entry",
            )

def check_hierarchy_semantics(
    root: Node, target: Node, operation: Operation, index: int
) -> None:
    """A child name is free, a child is delegated, and a delegation is pending."""
    if operation.type == DELEGATE:
        child_id = operation.parameters["child_id"]
        if find_partition(root, child_id) is not None:
            raise Rejection(
                STAGE_SEMANTICS,
                "duplicate_partition",
                f"the partition {child_id} already exists",
                op_index=index,
                field="child_id",
                expected="a partition name that is free",
            )
    elif operation.type == SUBMIT_RESULT:
        parent = require_parent(root, target.partition_id)
        if delegation_entry(parent, target.partition_id) is None:
            raise Rejection(
                STAGE_SEMANTICS,
                "not_a_child",
                f"{target.partition_id} has no delegation",
                op_index=index,
                field="target_partition_id",
                expected="a delegated child",
            )
    elif operation.type == CLOSE_DELEGATION:
        delegation = target.entries[operation.parameters["id"]]
        if delegation.fields.get("status") != "pending":
            raise Rejection(
                STAGE_SEMANTICS,
                "not_pending",
                f"the delegation {delegation.id} is {delegation.fields.get('status')}",
                op_index=index,
                field="id",
                expected="a pending delegation",
            )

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

def check_adopt_semantics(target: Node, operation: Operation, index: int) -> None:
    """An item is adopted once, and a conflicted item has to be accepted on purpose."""
    result = target.entries[operation.parameters["result_id"]]
    if result.kind != RESULT:
        raise Rejection(
            STAGE_SEMANTICS,
            "not_a_result",
            f"entry {result.id} is a {result.kind}, not a result",
            op_index=index,
            field="result_id",
            expected="a result entry",
        )
    item_index = operation.parameters["item"]
    _check_item_index(result, item_index, index)
    _check_item_kind(result, item_index, index)
    _check_item_conflict(result, item_index, operation, index)

def _check_item_index(result: Entry, item_index: int, index: int) -> None:
    """The item must exist in the result and must not have been adopted."""
    items: list[dict[str, Any]] = result.fields.get("items", [])
    if not 0 <= item_index < len(items):
        raise Rejection(
            STAGE_SEMANTICS,
            "item_out_of_range",
            f"the result holds {len(items)} items",
            op_index=index,
            field="item",
            expected=f"an index below {len(items)}",
        )
    if item_index in result.fields.get("adopted", []):
        raise Rejection(
            STAGE_SEMANTICS,
            "already_adopted",
            f"item {item_index} was already adopted",
            op_index=index,
            field="item",
            expected="an item that was not adopted",
        )

def _check_item_kind(result: Entry, item_index: int, index: int) -> None:
    """The item must be a kind the framework may write."""
    items: list[dict[str, Any]] = result.fields.get("items", [])
    item = items[item_index]
    kind = item.get("kind", "")
    if is_framework_kind(kind):
        raise Rejection(
            STAGE_SEMANTICS,
            "framework_kind",
            f"{kind} entries are written by the framework",
            op_index=index,
            field="item",
            expected="an item the framework may write",
        )
    check_kind_fields(kind, item.get("fields", {}), index, STAGE_SEMANTICS)

def _check_item_conflict(
    result: Entry, item_index: int, operation: Operation, index: int
) -> None:
    """A conflicted item has to be accepted on purpose."""
    conflict = _conflict_for(result, item_index)
    if conflict is None or operation.parameters.get("accept_conflict", False):
        return
    parent_entry = conflict.get("parent_entry")
    raise Rejection(
        STAGE_SEMANTICS,
        "unresolved_conflict",
        f"item {item_index} conflicts with the seed of entry {parent_entry}",
        op_index=index,
        field="item",
        expected=f"accept_conflict, or resolve the seed of entry {parent_entry} first",
    )

def _conflict_for(result: Entry, item_index: int) -> dict[str, Any] | None:
    """The conflict flagged for an item of a result, if there is one."""
    conflicts: list[dict[str, Any]] = result.fields.get("conflicts", [])
    for conflict in conflicts:
        if conflict.get("item") == item_index:
            return conflict
    return None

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
