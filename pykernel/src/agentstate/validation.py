"""Proposal validation.

The pipeline is a fixed order: structure, operation_types, parameters, references,
semantics, policy. The first three are static and look at the whole proposal; the
reference and semantics checks run against the evolving copy of the node, so an
operation may refer to an entry that an earlier operation of the same proposal
created.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from .kinds import GOAL, KINDS, TASK, validate_fields
from .models import (
    STAGE_OPERATION_TYPES,
    STAGE_PARAMETERS,
    STAGE_REFERENCES,
    STAGE_SEMANTICS,
    STAGE_STRUCTURE,
    Entry,
    Event,
    Node,
    Operation,
    Proposal,
    Rejection,
)
from .refs import alias_name, expect_id, expect_id_list, placeholder_fields, validate_aliases

ADD_ENTRY = "add_entry"
UPDATE_ENTRY = "update_entry"
RETRACT_ENTRY = "retract_entry"
LINK = "link"
CONFIRM_ENTRY = "confirm_entry"
RECORD_TOOL_REQUEST = "record_tool_request"
RECORD_TOOL_RESULT = "record_tool_result"
MARK_STALE = "mark_stale"

OPERATION_PARAMETERS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    ADD_ENTRY: (frozenset({"kind", "fields"}), frozenset({"depends_on", "ref"})),
    UPDATE_ENTRY: (frozenset({"id", "fields"}), frozenset()),
    RETRACT_ENTRY: (frozenset({"id", "reason"}), frozenset()),
    LINK: (frozenset({"id", "depends_on"}), frozenset()),
    CONFIRM_ENTRY: (frozenset({"id"}), frozenset()),
    RECORD_TOOL_REQUEST: (frozenset({"tool_name", "parameters"}), frozenset()),
    RECORD_TOOL_RESULT: (
        frozenset({"tool_name", "parameters", "status"}),
        frozenset({"output", "error"}),
    ),
}

CALLABLE_OPERATIONS = frozenset(OPERATION_PARAMETERS)


def validate_structure(proposal: Proposal) -> None:
    """Every proposal names itself and carries at least one well-formed operation."""
    if not proposal.proposal_id.strip():
        raise Rejection(
            STAGE_STRUCTURE,
            "invalid_proposal_id",
            "proposal_id must be a non-empty string",
            field="proposal_id",
            expected="non-empty string",
        )
    if not proposal.operations:
        raise Rejection(
            STAGE_STRUCTURE,
            "empty_operations",
            "operations must not be empty",
            field="operations",
            expected="at least one operation",
        )
    for index, operation in enumerate(proposal.operations):
        if not operation.type.strip():
            raise Rejection(
                STAGE_STRUCTURE,
                "invalid_operation_type",
                "operation.type must be a non-empty string",
                op_index=index,
                field="type",
                expected="non-empty string",
            )


def validate_operation_types(proposal: Proposal) -> None:
    """Every operation is one of the supported operation types."""
    for index, operation in enumerate(proposal.operations):
        if operation.type not in CALLABLE_OPERATIONS:
            raise Rejection(
                STAGE_OPERATION_TYPES,
                "unknown_operation_type",
                f"unsupported operation type: {operation.type}",
                op_index=index,
                field="type",
                expected=f"one of {sorted(CALLABLE_OPERATIONS)}",
            )


def validate_parameters(proposal: Proposal, node: Node | None) -> None:
    """Every operation carries the right fields, with the right types and enums."""
    for index, operation in enumerate(proposal.operations):
        required, optional = OPERATION_PARAMETERS[operation.type]
        params = operation.parameters
        if operation.type == ADD_ENTRY and "id" in params:
            raise Rejection(
                STAGE_PARAMETERS,
                "id_supplied",
                "add_entry must not supply an id; ids are framework-allocated",
                op_index=index,
                field="id",
                expected="no id",
            )
        allowed = required | optional
        for key in params:
            if key not in allowed:
                raise Rejection(
                    STAGE_PARAMETERS,
                    "unknown_parameter",
                    f"{operation.type} does not accept parameter {key}",
                    op_index=index,
                    field=key,
                    expected=f"one of {sorted(allowed)}",
                )
        for key in required:
            if key not in params:
                raise Rejection(
                    STAGE_PARAMETERS,
                    "missing_parameter",
                    f"{operation.type} requires parameter {key}",
                    op_index=index,
                    field=key,
                    expected="present",
                )
        _check_parameter_types(operation, index)
    validate_aliases(proposal, node)


def check_references(target: Node, operation: Operation, index: int) -> None:
    """The operation refers to entries that exist in the node as it now stands."""
    params = operation.parameters
    if operation.type == UPDATE_ENTRY:
        entry = _require_entry(target, params["id"], index)
        merged = {**entry.fields, **params["fields"]}
        _check_kind_fields(entry.kind, merged, index)
    elif operation.type == RETRACT_ENTRY:
        _require_entry(target, params["id"], index)
    elif operation.type == LINK:
        _require_entry(target, params["id"], index)
        for dependency in params["depends_on"]:
            _require_entry(target, dependency, index)
    elif operation.type == CONFIRM_ENTRY:
        _require_entry(target, params["id"], index)
    elif operation.type == ADD_ENTRY:
        for dependency in params.get("depends_on", []):
            _require_entry(target, dependency, index)
        if params["kind"] == TASK:
            goal = _require_entry(target, params["fields"]["goal_id"], index)
            if goal.kind != GOAL:
                raise Rejection(
                    STAGE_REFERENCES,
                    "not_a_goal",
                    f"entry {goal.id} is not a goal",
                    op_index=index,
                    field="goal_id",
                    expected="the id of a goal",
                )


def check_semantics(
    target: Node, operation: Operation, index: int, seen: dict[tuple[int, str], Any]
) -> None:
    """The operation is consistent with the state and with the rest of the proposal."""
    if operation.type == UPDATE_ENTRY:
        _check_update_semantics(target, operation, index, seen)
    elif operation.type == CONFIRM_ENTRY:
        _check_confirm_semantics(target, operation, index)
    elif operation.type == ADD_ENTRY and operation.parameters["kind"] == TASK:
        _check_new_task_semantics(target, operation, index)


def _check_confirm_semantics(target: Node, operation: Operation, index: int) -> None:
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


def _check_update_semantics(
    target: Node, operation: Operation, index: int, seen: dict[tuple[int, str], Any]
) -> None:
    entry = target.entries[operation.parameters["id"]]
    for key, value in operation.parameters["fields"].items():
        marker = (entry.id, key)
        if marker in seen and seen[marker] != value:
            raise Rejection(
                STAGE_SEMANTICS,
                "contradictory_update",
                f"entry {entry.id} is given two values for {key}",
                op_index=index,
                field=key,
                expected="one consistent value per field",
            )
        seen[marker] = value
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


def _check_new_task_semantics(target: Node, operation: Operation, index: int) -> None:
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


def check_base_version(target: Node, proposal: Proposal) -> None:
    """Reject a proposal built against a version whose entries have moved on."""
    base = proposal.base_version
    if base is None:
        return
    if base > target.version:
        raise Rejection(
            STAGE_REFERENCES,
            "base_version_ahead",
            f"base_version {base} is ahead of version {target.version}",
            field="base_version",
            expected=f"a version up to {target.version}",
        )
    touched = touched_entry_ids(proposal)
    if not touched:
        return
    for event in target.events:
        if event.version_id <= base:
            continue
        if event_entry_ids(event) & touched:
            raise Rejection(
                STAGE_REFERENCES,
                "base_version_stale",
                f"entries touched by this proposal changed after version {base}",
                field="base_version",
                expected=f"version {base} to still be current",
            )


def touched_entry_ids(proposal: Proposal) -> set[int]:
    """The concrete entries a proposal refers to; an alias names an entry of this proposal."""
    touched: set[int] = set()
    for operation in proposal.operations:
        params = operation.parameters
        if operation.type in (UPDATE_ENTRY, RETRACT_ENTRY, LINK):
            touched.update(_as_ids([params.get("id")]))
        elif operation.type == ADD_ENTRY:
            touched.update(_as_ids(params.get("depends_on", [])))
            if params["kind"] == TASK:
                touched.update(_as_ids([params["fields"].get("goal_id")]))
    return touched


def _as_ids(values: list[Any]) -> set[int]:
    """The integer ids among the values."""
    return {value for value in values if isinstance(value, int) and not isinstance(value, bool)}


def event_entry_ids(event: Event) -> set[int]:
    """The entries an event refers to."""
    params = event.operation.get("parameters", {})
    identifiers: set[int] = set()
    for key in ("id", "new_id"):
        value = params.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            identifiers.add(value)
    for key in ("depends_on", "supersedes"):
        value = params.get(key)
        if isinstance(value, list):
            identifiers.update(
                item for item in value if isinstance(item, int) and not isinstance(item, bool)
            )
    return identifiers


def _check_parameter_types(operation: Operation, index: int) -> None:
    params = operation.parameters
    if operation.type == ADD_ENTRY:
        _check_add_entry_params(operation, index)
    elif operation.type == UPDATE_ENTRY:
        expect_id(params["id"], "id", index)
        _expect_dict(params["fields"], "fields", index)
    elif operation.type == RETRACT_ENTRY:
        expect_id(params["id"], "id", index)
        _expect_str(params["reason"], "reason", index)
    elif operation.type == LINK:
        expect_id(params["id"], "id", index)
        expect_id_list(params["depends_on"], "depends_on", index)
    elif operation.type == CONFIRM_ENTRY:
        expect_id(params["id"], "id", index)
    elif operation.type == RECORD_TOOL_REQUEST:
        _check_tool_params(operation, index)
    elif operation.type == RECORD_TOOL_RESULT:
        _check_tool_params(operation, index)
        status = _expect_str(params["status"], "status", index)
        if status not in ("completed", "failed"):
            raise Rejection(
                STAGE_PARAMETERS,
                "invalid_status",
                "record_tool_result.status must be completed or failed",
                op_index=index,
                field="status",
                expected="completed|failed",
            )
        if "error" in params and params["error"] is not None:
            _expect_str(params["error"], "error", index)


def _check_add_entry_params(operation: Operation, index: int) -> None:
    params = operation.parameters
    kind = _expect_str(params["kind"], "kind", index)
    if kind not in KINDS:
        raise Rejection(
            STAGE_PARAMETERS,
            "unknown_kind",
            f"unknown entry kind: {kind}",
            op_index=index,
            field="kind",
            expected=f"one of {sorted(KINDS)}",
        )
    _check_kind_fields(kind, placeholder_fields(kind, params["fields"]), index)
    if "depends_on" in params:
        expect_id_list(params["depends_on"], "depends_on", index)
    if "ref" in params:
        alias_name(params["ref"], index)


def _check_tool_params(operation: Operation, index: int) -> None:
    params = operation.parameters
    _expect_str(params["tool_name"], "tool_name", index)
    _expect_dict(params["parameters"], "parameters", index)


def _check_kind_fields(kind: str, fields: Any, index: int) -> None:
    if not isinstance(fields, dict):
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_fields",
            f"{kind} fields must be an object",
            op_index=index,
            field="fields",
            expected=f"the schema of kind {kind}",
        )
    try:
        validate_fields(kind, fields)
    except ValidationError as error:
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_fields",
            f"{kind} fields are invalid: {error}",
            op_index=index,
            field="fields",
            expected=f"the schema of kind {kind}",
        ) from error


def _require_entry(target: Node, entry_id: int, index: int) -> Entry:
    entry = target.entries.get(entry_id)
    if entry is None:
        raise Rejection(
            STAGE_REFERENCES,
            "unknown_entry",
            f"entry {entry_id} does not exist",
            op_index=index,
            field="id",
            expected="an existing entry id",
        )
    return entry


def _expect_str(value: Any, field: str, index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_parameter_type",
            f"{field} must be a non-empty string",
            op_index=index,
            field=field,
            expected="non-empty string",
        )
    return value


def _expect_dict(value: Any, field: str, index: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_parameter_type",
            f"{field} must be an object",
            op_index=index,
            field=field,
            expected="object",
        )
    return value
