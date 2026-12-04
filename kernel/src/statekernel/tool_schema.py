"""The schema of the tool a model calls to change the state.

The schema is generated from the help text and the operation table, so the tool a
model is offered and the rules the kernel enforces cannot drift apart. Four
shapes are available, all from the same source:

- `flat`: one tool, the operations a list of {type, parameters}, the parameters
  say nothing about their types;
- `shared`: one tool, the operations a list of {type, parameters}, and the
  parameters are typed: one set, shared by the operations;
- `typed`: one tool, the operations a list of objects, one typed parameter set
  per operation;
- `split`: one tool per operation, with typed flat parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .help import kinds_help, operation_help
from .models import ADD_ENTRY, CONFIRM_ENTRY, LINK, RETRACT_ENTRY, UPDATE_ENTRY
from .parameters import MODEL_OPERATIONS, OPERATION_PARAMETERS
from .tool_parameters import parameter_schema

TOOL_NAME = "update_state"
TOOL_SHAPES = ("flat", "shared", "typed", "split")

TOOL_DESCRIPTION = (
    "Record what you know in the state. The state is your own record: the facts "
    "you have learned, the work you have planned, the items you have set up.\n"
    "Send every operation to apply in one call, in order. Each operation has a type "
    "and its parameters; the types and the parameters each one takes are listed "
    "below. An entry id may be an integer, or an alias {\"ref\": \"<alias>\"} that "
    "names an entry an earlier operation of the same call created. The call applies "
    "everything or nothing: if one operation is refused, nothing is applied and the "
    "refusal says which operation, which field and what was expected. The reply "
    "confirms the ids that were allocated, or explains the refusal.\n"
    "For example, to record that a flight costs 200: {\"type\": \"add_entry\", "
    "\"parameters\": {\"kind\": \"fact\", \"fields\": {\"type\": \"cost\", \"value\": "
    "200, \"source\": \"model\"}}}."
)

OPERATIONS_HEADING = "ALLOWED OPERATIONS"
KINDS_HEADING = "KINDS"


@dataclass(frozen=True)
class OperationSpec:
    """One operation the model may propose, with its parameters."""

    name: str
    required: tuple[str, ...]
    optional: tuple[str, ...]


def build_tool_schema(shape: str = "flat") -> dict[str, Any]:
    """The definition of the update_state tool, in the given shape.

    The `split` shape is a set of tools, one per operation; use
    `build_tool_schemas` for it.
    """
    if shape == "split":
        raise ValueError("the split shape is a set of tools, one per operation")
    specs = operation_specs(operation_help())
    return {
        "name": TOOL_NAME,
        "description": _description(specs),
        "parameters": {
            "type": "object",
            "properties": {
                "operations": _operations_property(specs, shape),
                "base_version": {
                    "type": "integer",
                    "description": (
                        "The version the caller read. The proposal is refused if the "
                        "entries it touches have moved on since that version."
                    ),
                },
            },
            "required": ["operations"],
            "additionalProperties": False,
        },
    }


def build_tool_schemas(shape: str = "flat") -> list[dict[str, Any]]:
    """The tools the model is offered, in the given shape."""
    if shape != "split":
        return [build_tool_schema(shape)]
    specs = operation_specs(operation_help())
    return [_split_tool(spec) for spec in specs if spec.name in MODEL_OPERATIONS]


def operation_specs(text: str) -> list[OperationSpec]:
    """The operations the help text describes, with their parameters."""
    lines = text.splitlines()
    start = _heading_index(lines, OPERATIONS_HEADING)
    end = _heading_index(lines, KINDS_HEADING)
    if start < 0 or end < 0 or end < start:
        raise ValueError("the help text does not hold the operations section")
    return _blocks(lines[start + 1 : end])


def _heading_index(lines: list[str], heading: str) -> int:
    """Where the heading sits in the lines, or -1."""
    return lines.index(heading) if heading in lines else -1


def _blocks(lines: list[str]) -> list[OperationSpec]:
    """The operation blocks of the section: a name and its two parameter lines."""
    specs: list[OperationSpec] = []
    index = 0
    while index < len(lines):
        name = lines[index].strip()
        index += 1
        if not name:
            continue
        required: tuple[str, ...] = ()
        optional: tuple[str, ...] = ()
        found = False
        while index < len(lines) and lines[index].startswith(" "):
            label, _, values = lines[index].strip().partition(":")
            if label == "required":
                required = _names(values)
                found = True
            elif label == "optional":
                optional = _names(values)
            index += 1
        if found:
            specs.append(OperationSpec(name=name, required=required, optional=optional))
    return specs


def _names(values: str) -> tuple[str, ...]:
    """The parameter names of one line."""
    text = values.strip()
    if not text or text == "(none)":
        return ()
    return tuple(name.strip() for name in text.split(",") if name.strip())


def _operations_property(specs: list[OperationSpec], shape: str) -> dict[str, Any]:
    """The schema of the list of operations."""
    if shape == "typed":
        return {
            "type": "array",
            "description": "The operations to apply, in order.",
            "items": {"oneOf": [_typed_operation(spec) for spec in specs]},
        }
    if shape == "shared":
        return {
            "type": "array",
            "description": "The operations to apply, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": [spec.name for spec in specs]},
                    "parameters": _shared_parameters(specs),
                },
                "required": ["type", "parameters"],
            },
        }
    return {
        "type": "array",
        "description": "The operations to apply, in order.",
        "items": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": [spec.name for spec in specs]},
                "parameters": {"type": "object", "description": "The parameters of the operation."},
            },
            "required": ["type", "parameters"],
        },
    }


def _typed_operation(spec: OperationSpec) -> dict[str, Any]:
    """One operation, with its own typed parameter set."""
    return {
        "type": "object",
        "title": spec.name,
        "description": _operation_description(spec),
        "properties": {
            "type": {"type": "string", "enum": [spec.name]},
            "parameters": _operation_parameters(spec),
        },
        "required": ["type", "parameters"],
    }


def _operation_parameters(spec: OperationSpec) -> dict[str, Any]:
    """The parameters of one operation, typed as the operation table says."""
    definition = OPERATION_PARAMETERS[spec.name]
    properties = {
        name: parameter_schema(name, definition) for name in sorted(definition.allowed)
    }
    return {
        "type": "object",
        "description": "The parameters of the operation.",
        "properties": properties,
        "required": sorted(definition.required),
        "additionalProperties": False,
    }


def _shared_parameters(specs: list[OperationSpec]) -> dict[str, Any]:
    """The parameters of every operation, in one typed set."""
    properties: dict[str, dict[str, Any]] = {}
    for spec in specs:
        for name, schema in _operation_parameters(spec)["properties"].items():
            properties[name] = _merge_schema(properties.get(name), schema)
    return {
        "type": "object",
        "description": "The parameters of the operation.",
        "properties": properties,
        "required": [],
        "additionalProperties": False,
    }


def _merge_schema(current: dict[str, Any] | None, schema: dict[str, Any]) -> dict[str, Any]:
    """The schema two operations agree on for the same parameter."""
    if current is None:
        return schema
    merged = dict(current)
    if merged.get("type") != schema.get("type"):
        merged["type"] = "object"
    if "enum" in schema:
        merged["enum"] = sorted(set(merged.get("enum", [])) | set(schema["enum"]))
    if "items" in schema and "items" not in merged:
        merged["items"] = schema["items"]
    return merged


def _split_tool(spec: OperationSpec) -> dict[str, Any]:
    """One tool per operation, with typed flat parameters."""
    return {
        "name": spec.name,
        "description": _operation_description(spec),
        "parameters": _operation_parameters(spec),
    }


def _operation_description(spec: OperationSpec) -> str:
    """The description of one operation: what it takes and one example."""
    definition = OPERATION_PARAMETERS[spec.name]
    required = ", ".join(sorted(definition.required)) or "(none)"
    optional = ", ".join(sorted(definition.optional)) or "(none)"
    example = _example(spec.name)
    return f"{spec.name}. Required: {required}. Optional: {optional}. Example: {example}"


def _example(operation: str) -> str:
    """One example of an operation, as the model would write it."""
    if operation == ADD_ENTRY:
        return (
            '{"type": "add_entry", "parameters": {"kind": "fact", "fields": '
            '{"type": "cost", "value": 200, "source": "model"}}}'
        )
    if operation == UPDATE_ENTRY:
        return '{"type": "update_entry", "parameters": {"id": 1, "fields": {"value": 210}}}'
    if operation == RETRACT_ENTRY:
        return '{"type": "retract_entry", "parameters": {"id": 1, "reason": "not needed"}}'
    if operation == LINK:
        return '{"type": "link", "parameters": {"id": 1, "depends_on": [2]}}'
    if operation == CONFIRM_ENTRY:
        return '{"type": "confirm_entry", "parameters": {"id": 1}}'
    return '{"type": "' + operation + '", "parameters": {}}'


def _description(specs: list[OperationSpec]) -> str:
    """The tool description: what the tool does, what each operation takes and the kinds."""
    lines = [TOOL_DESCRIPTION, "", "Operations:"]
    lines.extend(f"- {_operation_description(spec)}" for spec in specs)
    lines.extend(["", kinds_help()])
    return "\n".join(lines)
