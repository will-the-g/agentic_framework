"""The schema of the tool a model calls to change the state.

The schema is generated from the help text, so the tool a model is offered and
the rules the kernel enforces cannot drift apart: an operation the help does not
describe is not in the schema, and a test fails when the two disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .help import operation_help

TOOL_NAME = "update_state"

TOOL_DESCRIPTION = (
    "Record what you know in the state. The state is your own record: the facts "
    "you have learned, the work you have planned, the items you have set up. It is "
    "not a log of the tools you called: the tools already left their trace, and "
    "the world they read is not yours to copy.\n"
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


def build_tool_schema() -> dict[str, Any]:
    """The definition of the `update_state` tool: its name, description and schema.

    The operation names and their parameters come from the help text, so the tool
    offers exactly what the kernel documents.
    """
    specs = operation_specs(operation_help())
    return {
        "name": TOOL_NAME,
        "description": _description(specs),
        "parameters": _parameters_schema(specs),
    }


def _parameters_schema(specs: list[OperationSpec]) -> dict[str, Any]:
    """The schema of the arguments: the operations to apply, and the version."""
    return {
        "type": "object",
        "properties": {
            "operations": _operations_schema(specs),
            "base_version": _base_version_schema(),
        },
        "required": ["operations"],
        "additionalProperties": False,
    }


def _operations_schema(specs: list[OperationSpec]) -> dict[str, Any]:
    """The schema of the list of operations."""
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
            "additionalProperties": False,
        },
    }


def _base_version_schema() -> dict[str, Any]:
    """The schema of the version the caller read."""
    return {
        "type": "integer",
        "description": (
            "The version the caller read. The proposal is refused if the entries it "
            "touches have moved on since that version."
        ),
    }


def operation_specs(text: str) -> list[OperationSpec]:
    """The operations the help text describes, with their parameters.

    The text is the source: an operation the kernel supports but the help does
    not describe is not offered to a model.
    """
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
    """The operation blocks of the section: a name and its two parameter lines.

    A line that carries no parameters is prose, not an operation; a test checks
    that no operation of the kernel is missing from the blocks.
    """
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


def operation_description(spec: OperationSpec) -> str:
    """The description of one operation: the parameters it takes."""
    required = ", ".join(spec.required) if spec.required else "(none)"
    optional = ", ".join(spec.optional) if spec.optional else "(none)"
    return f"{spec.name}. Required: {required}. Optional: {optional}."


def _description(specs: list[OperationSpec]) -> str:
    """The tool description: what the tool does, and what each operation takes."""
    lines = [TOOL_DESCRIPTION, "", "Operations:"]
    lines.extend(f"- {operation_description(spec)}" for spec in specs)
    return "\n".join(lines)
