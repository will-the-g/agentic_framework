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

from .hierarchy import CHILD_ID_PATTERN
from .kinds import GOAL, KINDS, TASK, validate_fields
from .models import (
    ADD_ENTRY,
    ADOPT_ITEM,
    CLOSE_DELEGATION,
    CONFIRM_ENTRY,
    DELEGATE,
    LINK,
    RECORD_TOOL_REQUEST,
    RECORD_TOOL_RESULT,
    RETRACT_ENTRY,
    STAGE_OPERATION_TYPES,
    STAGE_PARAMETERS,
    STAGE_REFERENCES,
    STAGE_STRUCTURE,
    SUBMIT_RESULT,
    UPDATE_ENTRY,
    Entry,
    Node,
    Operation,
    Proposal,
    Rejection,
)
from .refs import (
    alias_name,
    expect_id,
    expect_id_list,
    expect_int_list,
    placeholder_fields,
    validate_aliases,
)
from .semantics import (
    check_adopt_semantics,
    check_confirm_semantics,
    check_framework_kind,
    check_hierarchy_semantics,
    check_named_entries_valid,
    check_new_task_semantics,
    check_update_semantics,
    named_entry_ids,
)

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
    DELEGATE: (frozenset({"child_id", "brief"}), frozenset({"seeds", "group", "profile"})),
    SUBMIT_RESULT: (frozenset({"summary", "items", "status"}), frozenset()),
    CLOSE_DELEGATION: (frozenset({"id", "status"}), frozenset({"collect"})),
    ADOPT_ITEM: (frozenset({"result_id", "item"}), frozenset({"accept_conflict"})),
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
    for field, entry_id in named_entry_ids(target, operation):
        _require_entry(target, entry_id, index, field)
    params = operation.parameters
    if operation.type == UPDATE_ENTRY:
        entry = target.entries[params["id"]]
        merged = {**entry.fields, **params["fields"]}
        _check_kind_fields(entry.kind, merged, index)
    elif operation.type == ADD_ENTRY and params["kind"] == TASK:
        goal = target.entries[params["fields"]["goal_id"]]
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
    root: Node,
    target: Node,
    operation: Operation,
    index: int,
    seen: dict[tuple[int, str], Any],
) -> None:
    """The operation is consistent with the state and with the rest of the proposal."""
    check_named_entries_valid(target, operation, index)
    check_framework_kind(target, operation, index)
    check_hierarchy_semantics(root, target, operation, index)
    if operation.type == UPDATE_ENTRY:
        check_update_semantics(target, operation, index, seen)
    elif operation.type == ADOPT_ITEM:
        check_adopt_semantics(target, operation, index)
    elif operation.type == CONFIRM_ENTRY:
        check_confirm_semantics(target, operation, index)
    elif operation.type == ADD_ENTRY and operation.parameters["kind"] == TASK:
        check_new_task_semantics(target, operation, index)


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
        _check_status(params["status"], index, ("completed", "failed"), "record_tool_result.status")
        if "error" in params and params["error"] is not None:
            _expect_str(params["error"], "error", index)
    elif operation.type == DELEGATE:
        _check_delegate_params(operation, index)
    elif operation.type == SUBMIT_RESULT:
        _check_submit_result_params(params, index)
    elif operation.type == CLOSE_DELEGATION:
        _check_close_delegation_params(params, index)
    elif operation.type == ADOPT_ITEM:
        _check_adopt_item_params(params, index)


def _check_status(status: Any, index: int, allowed: tuple[str, ...], field: str) -> None:
    value = _expect_str(status, field, index)
    if value not in allowed:
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_status",
            f"{field} must be {' or '.join(allowed)}",
            op_index=index,
            field=field,
            expected="|".join(allowed),
        )


def _check_submit_result_params(params: dict[str, Any], index: int) -> None:
    _expect_str(params["summary"], "summary", index)
    expect_int_list(params["items"], "items", index)
    _check_status(params["status"], index, ("completed", "failed"), "submit_result.status")


def _check_close_delegation_params(params: dict[str, Any], index: int) -> None:
    expect_id(params["id"], "id", index)
    _check_status(params["status"], index, ("timed_out", "cancelled"), "close_delegation.status")
    _expect_bool(params, "collect", index)


def _check_adopt_item_params(params: dict[str, Any], index: int) -> None:
    expect_id(params["result_id"], "result_id", index)
    _expect_int(params["item"], "item", index)
    _expect_bool(params, "accept_conflict", index)


def _expect_bool(params: dict[str, Any], field: str, index: int) -> None:
    """An optional flag must be a boolean when it is given."""
    if field in params and not isinstance(params[field], bool):
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_parameter_type",
            f"{field} must be a boolean",
            op_index=index,
            field=field,
            expected="a boolean",
        )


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


def _check_delegate_params(operation: Operation, index: int) -> None:
    params = operation.parameters
    child_id = _expect_str(params["child_id"], "child_id", index)
    if not CHILD_ID_PATTERN.fullmatch(child_id):
        raise Rejection(
            STAGE_PARAMETERS,
            "bad_child_id",
            f"{child_id!r} is not a usable partition name",
            op_index=index,
            field="child_id",
            expected="a name matching ^[a-z][a-z0-9_]{0,31}$",
        )
    _expect_str(params["brief"], "brief", index)
    if "seeds" in params:
        expect_int_list(params["seeds"], "seeds", index)
    if "group" in params and params["group"] is not None:
        _expect_str(params["group"], "group", index)
    if "profile" in params and params["profile"] is not None:
        _expect_str(params["profile"], "profile", index)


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


def _require_entry(target: Node, entry_id: int, index: int, field: str = "id") -> Entry:
    entry = target.entries.get(entry_id)
    if entry is None:
        raise Rejection(
            STAGE_REFERENCES,
            "unknown_entry",
            f"entry {entry_id} does not exist",
            op_index=index,
            field=field,
            expected="an existing entry id",
        )
    return entry


def _expect_int(value: Any, field: str, index: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_parameter_type",
            f"{field} must be an integer",
            op_index=index,
            field=field,
            expected="integer",
        )
    return value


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
