"""The model-facing tool: apply a proposal the model wrote.

The tool never raises. A model that sends nonsense, or a proposal the kernel
refuses, gets a reply it can act on: what was applied, or which operation failed,
on which field, and what was expected.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from .help import operation_help_block
from .models import (
    MARK_STALE,
    STAGE_STRUCTURE,
    UPDATE_ENTRY,
    Author,
    Entry,
    Event,
    Node,
    Proposal,
    Rejection,
    ToolReply,
)
from .parameters import CALLABLE_OPERATIONS
from .runtime import Runtime


def handle_update_state(
    runtime: Runtime,
    arguments: Any,
    proposal_id: str,
    author: Author = "model",
) -> ToolReply:
    """Apply the proposal in the arguments and answer the model.

    The arguments are validated first, so a malformed call is refused with a
    message of its own; the kernel then applies the proposal atomically. Either
    way the reply says what happened, and the caller never sees an exception.
    """
    try:
        proposal = _build_proposal(arguments, proposal_id, author)
    except Rejection as rejection:
        return ToolReply(ok=False, text=_refusal_text(rejection, None))
    before = runtime.node
    try:
        after = runtime.apply_proposal(proposal)
    except Rejection as rejection:
        return ToolReply(ok=False, text=_refusal_text(rejection, proposal))
    return ToolReply(ok=True, text=_applied_text(proposal, before, after))


def _build_proposal(arguments: Any, proposal_id: str, author: Author) -> Proposal:
    """The proposal in the arguments, refused when the arguments are malformed."""
    if not isinstance(arguments, dict):
        raise _malformed("the arguments must be an object", "arguments")
    raw_operations = arguments.get("operations")
    if not isinstance(raw_operations, list):
        raise _malformed("operations must be a list", "operations")
    operations = [_operation(raw, index) for index, raw in enumerate(raw_operations)]
    base_version = _base_version(arguments)
    try:
        return Proposal(
            proposal_id=proposal_id,
            operations=operations,
            base_version=base_version,
            author=author,
        )
    except ValidationError as error:
        raise _malformed(f"the proposal is not valid: {error}", "operations") from error


def _operation(raw: Any, index: int) -> Any:
    """One operation of the arguments, refused when it is malformed."""
    if not isinstance(raw, dict):
        raise _malformed(f"operation {index} must be an object", "operations")
    kind = raw.get("type")
    if not isinstance(kind, str) or not kind.strip():
        raise _malformed(f"operation {index} needs a type", "type")
    parameters = raw.get("parameters")
    if not isinstance(parameters, dict):
        raise _malformed(f"operation {index} needs its parameters", "parameters")
    return {"type": kind, "parameters": parameters}


def _base_version(arguments: dict[str, Any]) -> int | None:
    """The version the caller read, refused when it is not a whole number."""
    raw = arguments.get("base_version")
    if raw is None:
        return None
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise _malformed("base_version must be an integer", "base_version")
    return raw


def _malformed(message: str, field: str) -> Rejection:
    """The refusal of a malformed call."""
    return Rejection(
        STAGE_STRUCTURE,
        "malformed_tool_arguments",
        message,
        field=field,
        expected="arguments that match the tool schema",
    )


def _applied_text(proposal: Proposal, before: Node, after: Node) -> str:
    """What the proposal applied: the ids it allocated and the aliases it resolved."""
    created = _created_entries(before, after)
    lines = [
        f"Applied {len(proposal.operations)} operation(s) at version {after.version}.",
        "Entries created: "
        + (", ".join(f"{entry.kind}#{entry.id}" for entry in created) or "(none)"),
    ]
    aliases = _aliases(proposal, after)
    if aliases:
        lines.append("Aliases resolved: " + ", ".join(aliases))
    return "\n".join(lines)


def _aliases(proposal: Proposal, after: Node) -> list[str]:
    """The aliases the proposal defined and the ids they resolved to."""
    events = _proposal_events(after)
    aliases: list[str] = []
    for operation, event in zip(proposal.operations, events, strict=False):
        alias = operation.parameters.get("ref")
        if not isinstance(alias, str):
            continue
        entry_id = _allocated_id(event)
        if entry_id is not None:
            aliases.append(f"{alias} -> {entry_id}")
    return aliases


def _proposal_events(after: Node) -> list[Event]:
    """The events the proposal wrote, one per operation, in order.

    A change of a dependency also writes a `mark_stale` event; those are not
    operations of their own, so they are left out.
    """
    return [
        event
        for event in after.events
        if event.version_id == after.version and event.type != MARK_STALE
    ]


def _allocated_id(event: Event) -> int | None:
    """The id the event allocated."""
    parameters = event.operation.get("parameters")
    if not isinstance(parameters, dict):
        return None
    key = "new_id" if event.type == UPDATE_ENTRY else "id"
    value = parameters.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _refusal_text(rejection: Rejection, proposal: Proposal | None) -> str:
    """The text the model is told when its proposal is refused."""
    lines = [
        f"Refused: rule={rejection.rule} stage={rejection.stage} "
        f"op_index={rejection.op_index} field={rejection.field}",
        rejection.message,
    ]
    if rejection.expected:
        lines.append(f"Expected: {rejection.expected}")
    operation = _operation_at(rejection, proposal)
    if operation is not None:
        lines.append(f"Help for {operation}:")
        lines.append(operation_help_block(operation))
    return "\n".join(lines)


def _operation_at(rejection: Rejection, proposal: Proposal | None) -> str | None:
    """The type of the operation the refusal is about, when it is one the kernel knows."""
    if proposal is None or rejection.op_index is None:
        return None
    if rejection.op_index < 0 or rejection.op_index >= len(proposal.operations):
        return None
    operation = proposal.operations[rejection.op_index].type
    if operation not in CALLABLE_OPERATIONS:
        return None
    return operation


def _created_entries(before: Node, after: Node) -> list[Entry]:
    """The entries the proposal created."""
    return [
        entry
        for entry_id, entry in sorted(after.entries.items())
        if entry_id not in before.entries
    ]
