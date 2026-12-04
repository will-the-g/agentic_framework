"""The parameters stage: what an operation's own fields must look like.

The checks here read the proposal only. They never look at the state."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from .kinds import KINDS, validate_fields
from .models import (
    ADD_ENTRY,
    CONFIRM_ENTRY,
    LINK,
    RECORD_TOOL_REQUEST,
    RECORD_TOOL_RESULT,
    RETRACT_ENTRY,
    STAGE_PARAMETERS,
    UPDATE_ENTRY,
    Operation,
    Rejection,
)
from .refs import alias_name, expect_id, expect_id_list, placeholder_fields

MODEL_OWNED = "model"
HARNESS_OWNED = "harness"

# Every operation, its parameters and who may propose it. The harness owns the
# operations that record what the harness itself did, so a model-authored proposal
# may not contain them.
OPERATION_PARAMETERS: dict[str, tuple[frozenset[str], frozenset[str], str]] = {
    ADD_ENTRY: (
        frozenset({"kind", "fields"}),
        frozenset({"depends_on", "ref"}),
        MODEL_OWNED,
    ),
    UPDATE_ENTRY: (frozenset({"id", "fields"}), frozenset(), MODEL_OWNED),
    RETRACT_ENTRY: (frozenset({"id", "reason"}), frozenset(), MODEL_OWNED),
    LINK: (frozenset({"id", "depends_on"}), frozenset(), MODEL_OWNED),
    CONFIRM_ENTRY: (frozenset({"id"}), frozenset(), MODEL_OWNED),
    RECORD_TOOL_REQUEST: (
        frozenset({"tool_name", "parameters"}),
        frozenset(),
        HARNESS_OWNED,
    ),
    RECORD_TOOL_RESULT: (
        frozenset({"tool_name", "parameters", "status"}),
        frozenset({"output", "error"}),
        HARNESS_OWNED,
    ),
}

CALLABLE_OPERATIONS = frozenset(OPERATION_PARAMETERS)
MODEL_OPERATIONS = frozenset(
    name for name, (_, _, owner) in OPERATION_PARAMETERS.items() if owner == MODEL_OWNED
)
HARNESS_OPERATIONS = frozenset(
    name for name, (_, _, owner) in OPERATION_PARAMETERS.items() if owner == HARNESS_OWNED
)
HARNESS_AUTHORS = frozenset({"tool", "system"})

def check_parameter_types(operation: Operation, index: int) -> None:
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
    check_kind_fields(kind, placeholder_fields(kind, params["fields"]), index, STAGE_PARAMETERS)
    if "depends_on" in params:
        expect_id_list(params["depends_on"], "depends_on", index)
    if "ref" in params:
        alias_name(params["ref"], index)

def _check_tool_params(operation: Operation, index: int) -> None:
    params = operation.parameters
    _expect_str(params["tool_name"], "tool_name", index)
    _expect_dict(params["parameters"], "parameters", index)

def check_kind_fields(kind: str, fields: Any, index: int, stage: str) -> None:
    """The fields must satisfy the schema of their kind."""
    if not isinstance(fields, dict):
        raise Rejection(
            stage,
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
            stage,
            "invalid_fields",
            f"{kind} fields are invalid: {error}",
            op_index=index,
            field="fields",
            expected=f"the schema of kind {kind}",
        ) from error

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
            expected="an object",
        )
    return value
