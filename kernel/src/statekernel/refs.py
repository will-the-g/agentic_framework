"""Proposal-local aliases.

An operation may name an entry that an earlier operation of the same proposal
created, by giving a ref object where an id is expected. An alias lives for one
proposal only: a stored event always holds the concrete id.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from .kinds import KINDS, entry_fields
from .models import (
    STAGE_PARAMETERS,
    STAGE_REFERENCES,
    EntryRef,
    Node,
    Operation,
    Proposal,
    Rejection,
)

ALIAS_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


def is_alias(value: str) -> bool:
    """True when a string is a well-formed alias."""
    return ALIAS_PATTERN.fullmatch(value) is not None


def alias_name(value: Any, index: int) -> str:
    """The alias an operation defines, checked against the alias syntax."""
    if not isinstance(value, str) or not is_alias(value):
        raise Rejection(
            STAGE_PARAMETERS,
            "bad_ref_syntax",
            f"{value!r} is not a valid alias",
            op_index=index,
            field="ref",
            expected="a name matching ^[a-z][a-z0-9_]{0,31}$",
        )
    return value


def ref_alias(value: Any) -> str | None:
    """The alias a ref object names, or None when the value is not a ref object."""
    if not isinstance(value, dict):
        return None
    try:
        ref = EntryRef.model_validate(value)
    except ValidationError as error:
        raise Rejection(
            STAGE_PARAMETERS,
            "bad_ref_syntax",
            f"ref is malformed: {error}",
            field="ref",
            expected='{"ref": "<alias>"}',
        ) from error
    if not is_alias(ref.ref):
        raise Rejection(
            STAGE_PARAMETERS,
            "bad_ref_syntax",
            f"{ref.ref!r} is not a valid alias",
            field="ref",
            expected="a name matching ^[a-z][a-z0-9_]{0,31}$",
        )
    return ref.ref


def expect_id(value: Any, field: str, index: int) -> None:
    """Static check of an id position: an integer or a well-formed ref."""
    if isinstance(value, int) and not isinstance(value, bool):
        return
    if isinstance(value, dict):
        ref_alias(value)
        return
    raise Rejection(
        STAGE_PARAMETERS,
        "invalid_parameter_type",
        f"{field} must be an integer or a ref",
        op_index=index,
        field=field,
        expected='an integer or {"ref": "<alias>"}',
    )


def expect_id_list(value: Any, field: str, index: int) -> None:
    """Static check of a list of id positions."""
    if not isinstance(value, list):
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_parameter_type",
            f"{field} must be a list",
            op_index=index,
            field=field,
            expected="a list of ids or refs",
        )
    for item in value:
        expect_id(item, field, index)


def expect_int_list(value: Any, field: str, index: int) -> None:
    """Static check of a list of plain integers, where aliases are not allowed."""
    if not isinstance(value, list):
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_parameter_type",
            f"{field} must be a list",
            op_index=index,
            field=field,
            expected="a list of integers",
        )
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool):
            raise Rejection(
                STAGE_PARAMETERS,
                "invalid_parameter_type",
                f"{field} must be a list of integers",
                op_index=index,
                field=field,
                expected="a list of integers",
            )


def placeholder_fields(kind: str, fields: Any) -> Any:
    """The fields with alias placeholders, so the kind schema can be checked statically."""
    if not isinstance(fields, dict):
        return fields
    relaxed = dict(fields)
    for name in entry_fields(kind):
        if isinstance(relaxed.get(name), dict):
            relaxed[name] = 0
    return relaxed


def validate_aliases(proposal: Proposal, node: Node | None) -> None:
    """Check the aliases of a proposal: definitions are unique and never used early."""
    definitions = _definitions(proposal)
    for index, operation in enumerate(proposal.operations):
        for alias in used_aliases(operation, node):
            defined_at = definitions.get(alias)
            if defined_at is not None and defined_at >= index:
                raise Rejection(
                    STAGE_PARAMETERS,
                    "forward_ref",
                    f"alias {alias!r} is used before the operation that defines it",
                    op_index=index,
                    field="ref",
                    expected="an alias defined by an earlier operation",
                )


def resolve_operation(operation: Operation, node: Node, aliases: dict[str, int]) -> Operation:
    """The operation with every alias replaced by the concrete id it names."""
    params = dict(operation.parameters)
    for field in ("id", "result_id"):
        if field in params:
            params[field] = resolve_id(params[field], aliases, field)
    if "depends_on" in params:
        params["depends_on"] = [
            resolve_id(item, aliases, "depends_on") for item in params["depends_on"]
        ]
    params = _resolve_entry_fields(params, node, aliases)
    return Operation(type=operation.type, parameters=params)


def resolve_id(value: Any, aliases: dict[str, int], field: str) -> int:
    """The concrete id a value names, resolving an alias through the proposal."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    alias = ref_alias(value)
    if alias is None:
        raise Rejection(
            STAGE_PARAMETERS,
            "invalid_parameter_type",
            f"{field} must be an integer or a ref",
            field=field,
            expected='an integer or {"ref": "<alias>"}',
        )
    if alias not in aliases:
        raise Rejection(
            STAGE_REFERENCES,
            "unknown_ref",
            f"no entry named {alias!r} in this proposal",
            field=field,
            expected="an alias defined by an earlier operation of this proposal",
        )
    return aliases[alias]


def used_aliases(operation: Operation, node: Node | None) -> list[str]:
    """The aliases an operation refers to."""
    aliases: list[str] = []
    params = operation.parameters
    for field in ("id", "result_id"):
        raw_id = params.get(field)
        if isinstance(raw_id, dict):
            alias = ref_alias(raw_id)
            if alias is not None:
                aliases.append(alias)
    for item in params.get("depends_on") or []:
        if isinstance(item, dict):
            alias = ref_alias(item)
            if alias is not None:
                aliases.append(alias)
    kind = kind_of_params(params, node)
    if kind is not None:
        for name in entry_fields(kind):
            value = _field_value(params, name)
            if isinstance(value, dict):
                alias = ref_alias(value)
                if alias is not None:
                    aliases.append(alias)
    return aliases


def _definitions(proposal: Proposal) -> dict[str, int]:
    """The aliases a proposal defines, mapped to the operation that defines them."""
    definitions: dict[str, int] = {}
    for index, operation in enumerate(proposal.operations):
        raw = operation.parameters.get("ref")
        if raw is None:
            continue
        alias = alias_name(raw, index)
        if alias in definitions:
            raise Rejection(
                STAGE_PARAMETERS,
                "duplicate_ref",
                f"alias {alias!r} is defined twice",
                op_index=index,
                field="ref",
                expected="a unique alias",
            )
        definitions[alias] = index
    return definitions


def _resolve_entry_fields(
    params: dict[str, Any], node: Node, aliases: dict[str, int]
) -> dict[str, Any]:
    """Replace the aliases in the fields that name entries."""
    kind = kind_of_params(params, node)
    if kind is None:
        return params
    fields = params.get("fields")
    if not isinstance(fields, dict):
        return params
    resolved = dict(fields)
    for name in entry_fields(kind):
        if name in resolved:
            resolved[name] = resolve_id(resolved[name], aliases, name)
    params["fields"] = resolved
    return params


def kind_of_params(params: dict[str, Any], node: Node | None) -> str | None:
    """The kind whose entry-naming fields an operation may carry."""
    kind = params.get("kind")
    if isinstance(kind, str):
        return kind if kind in KINDS else None
    if node is None or not isinstance(params.get("fields"), dict):
        return None
    raw_id = params.get("id")
    if not isinstance(raw_id, int) or isinstance(raw_id, bool):
        return None
    entry = node.entries.get(raw_id)
    return entry.kind if entry is not None else None


def _field_value(params: dict[str, Any], name: str) -> Any:
    fields = params.get("fields")
    if not isinstance(fields, dict):
        return None
    return fields.get(name)
