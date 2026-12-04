"""The parameters of the operations, and who may propose them.

Every operation, the parameters it takes, the type of each parameter and the
owner of the operation are in one place, so the schema the model is offered and
the checks the kernel makes cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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

STRING = "string"
INTEGER = "integer"
OBJECT = "object"
ARRAY = "array"
ANY = "any"


@dataclass(frozen=True)
class OperationDefinition:
    """One operation: the parameters it takes, their types, and who may propose it.

    The types say what the kernel enforces. The enums say the values a parameter
    may take, and the items say the type of the members of an array parameter.
    """

    required: frozenset[str]
    optional: frozenset[str]
    owner: str
    types: dict[str, str] = field(default_factory=dict)
    enums: dict[str, tuple[str, ...]] = field(default_factory=dict)
    items: dict[str, str] = field(default_factory=dict)

    @property
    def allowed(self) -> frozenset[str]:
        """Every parameter the operation takes."""
        return self.required | self.optional


OPERATION_PARAMETERS: dict[str, OperationDefinition] = {
    ADD_ENTRY: OperationDefinition(
        required=frozenset({"kind", "fields"}),
        optional=frozenset({"depends_on", "ref"}),
        owner=MODEL_OWNED,
        types={"kind": STRING, "fields": OBJECT, "depends_on": ARRAY, "ref": STRING},
        enums={"kind": tuple(sorted(KINDS))},
        items={"depends_on": INTEGER},
    ),
    UPDATE_ENTRY: OperationDefinition(
        required=frozenset({"id", "fields"}),
        optional=frozenset(),
        owner=MODEL_OWNED,
        types={"id": INTEGER, "fields": OBJECT},
    ),
    RETRACT_ENTRY: OperationDefinition(
        required=frozenset({"id", "reason"}),
        optional=frozenset(),
        owner=MODEL_OWNED,
        types={"id": INTEGER, "reason": STRING},
    ),
    LINK: OperationDefinition(
        required=frozenset({"id", "depends_on"}),
        optional=frozenset(),
        owner=MODEL_OWNED,
        types={"id": INTEGER, "depends_on": ARRAY},
        items={"depends_on": INTEGER},
    ),
    CONFIRM_ENTRY: OperationDefinition(
        required=frozenset({"id"}),
        optional=frozenset(),
        owner=MODEL_OWNED,
        types={"id": INTEGER},
    ),
    RECORD_TOOL_REQUEST: OperationDefinition(
        required=frozenset({"tool_name", "parameters"}),
        optional=frozenset(),
        owner=HARNESS_OWNED,
        types={"tool_name": STRING, "parameters": OBJECT},
    ),
    RECORD_TOOL_RESULT: OperationDefinition(
        required=frozenset({"tool_name", "parameters", "status"}),
        optional=frozenset({"output", "error"}),
        owner=HARNESS_OWNED,
        types={
            "tool_name": STRING,
            "parameters": OBJECT,
            "status": STRING,
            "output": ANY,
            "error": STRING,
        },
    ),
}

CALLABLE_OPERATIONS = frozenset(OPERATION_PARAMETERS)
MODEL_OPERATIONS = frozenset(
    name for name, spec in OPERATION_PARAMETERS.items() if spec.owner == MODEL_OWNED
)
HARNESS_OPERATIONS = frozenset(
    name for name, spec in OPERATION_PARAMETERS.items() if spec.owner == HARNESS_OWNED
)
HARNESS_AUTHORS = frozenset({"tool", "system"})


def check_parameter_types(operation: Operation, index: int) -> None:
    """The parameters of an operation have the types its definition gives."""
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
