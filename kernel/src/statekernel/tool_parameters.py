"""The schema of one parameter, and of the fields of a kind.

The types come from the operation table, so the tool the model is offered and the
rules the kernel enforces cannot drift apart. The schema says what an argument
looks like; the kernel stays the strict one and refuses what does not fit.
"""

from __future__ import annotations

from typing import Any

from .kinds import KINDS, kind_model
from .parameters import ANY, ARRAY, INTEGER, OBJECT, STRING, OperationDefinition

JSON_TYPES = {
    STRING: {"type": "string"},
    INTEGER: {"type": "integer"},
    OBJECT: {"type": "object"},
    ARRAY: {"type": "array"},
    ANY: {},
}

PARAMETER_DESCRIPTIONS = {
    "kind": "The kind of the entry: goal, fact or task.",
    "fields": (
        "The fields of the entry, by kind: a goal has description, status and "
        "priority; a fact has type, value and source; a task has goal_id, "
        "description, status and assigned_to."
    ),
    "id": 'The id of the entry, as a whole number: 3, not "3".',
    "depends_on": "The ids of the entries this one depends on, as whole numbers.",
    "ref": (
        "The alias that names the entry this operation creates, so that a later "
        'operation of the same call can refer to it: "leg_1".'
    ),
    "reason": "Why the entry is retracted.",
    "tool_name": "The name of the tool.",
    "parameters": "The arguments of the tool.",
    "status": "Whether the tool succeeded: completed or failed.",
    "output": "What the tool returned.",
    "error": "What went wrong, when it did.",
}


def parameter_schema(name: str, definition: OperationDefinition) -> dict[str, Any]:
    """The schema of one parameter, with the description every tool needs."""
    schema: dict[str, Any] = dict(
        JSON_TYPES.get(definition.types.get(name, OBJECT), {"type": "object"})
    )
    schema["description"] = PARAMETER_DESCRIPTIONS.get(name, f"The {name} of the operation.")
    if name in definition.enums:
        schema["enum"] = list(definition.enums[name])
    if name in definition.items:
        schema["items"] = {"type": definition.items[name]}
    if name == "fields":
        schema["anyOf"] = [kind_fields(kind) for kind in sorted(KINDS)]
    return schema


def kind_fields(kind: str) -> dict[str, Any]:
    """The fields of a kind: their names and their types, and nothing required.

    The kernel is the strict one: it refuses the fields a kind does not have.
    The schema only says what the fields look like, so that a provider which
    checks the schema does not turn a refusal into a failed call.
    """
    schema = kind_model(kind).model_json_schema()
    return {
        "type": "object",
        "title": kind,
        "properties": schema.get("properties", {}),
        "additionalProperties": True,
    }
