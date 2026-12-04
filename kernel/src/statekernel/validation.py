"""Proposal validation.

The pipeline is a fixed order: structure, operation_types, parameters, references,
semantics, policy. The first three are static and look at the whole proposal; the
reference and semantics checks run against the evolving copy of the node, so an
operation may refer to an entry that an earlier operation of the same proposal
created.
"""

from __future__ import annotations

from typing import Any

from .models import (
    ADD_ENTRY,
    CONFIRM_ENTRY,
    STAGE_OPERATION_TYPES,
    STAGE_PARAMETERS,
    STAGE_STRUCTURE,
    UPDATE_ENTRY,
    Node,
    Operation,
    Proposal,
    Rejection,
)
from .parameters import (
    CALLABLE_OPERATIONS,
    HARNESS_AUTHORS,
    HARNESS_OPERATIONS,
    MODEL_OPERATIONS,
    OPERATION_PARAMETERS,
    check_parameter_types,
)
from .refs import validate_aliases
from .semantics import (
    check_confirm_semantics,
    check_named_entries_valid,
    check_update_semantics,
)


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
        if operation.type in HARNESS_OPERATIONS and proposal.author not in HARNESS_AUTHORS:
            raise Rejection(
                STAGE_OPERATION_TYPES,
                "harness_operation",
                f"{operation.type} belongs to the harness and is not offered to a model",
                op_index=index,
                field="type",
                expected=f"one of {sorted(MODEL_OPERATIONS)}",
            )

def validate_parameters(proposal: Proposal, node: Node | None) -> None:
    """Every operation carries the right fields, with the right types and enums."""
    for index, operation in enumerate(proposal.operations):
        definition = OPERATION_PARAMETERS[operation.type]
        required = definition.required
        optional = definition.optional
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
        check_parameter_types(operation, index)
    validate_aliases(proposal, node)

def check_semantics(
    target: Node,
    operation: Operation,
    index: int,
    seen: dict[tuple[int, str], Any],
) -> None:
    """The operation is consistent with the state and with the rest of the proposal."""
    check_named_entries_valid(target, operation, index)
    if operation.type == UPDATE_ENTRY:
        check_update_semantics(target, operation, index, seen)
    elif operation.type == CONFIRM_ENTRY:
        check_confirm_semantics(target, operation, index)
