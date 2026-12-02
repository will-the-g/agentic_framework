"""The operation handlers: what each operation does to a node.

A handler takes the operation, applies it to the target node and returns the events
it produced. The events are appended by the runtime, which owns the version and the
clock; replay reuses the same handlers on a rebuilt node.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from .hierarchy import (
    _op_close_delegation,
    _op_delegate,
    _op_receive_result,
    _op_submit_result,
)
from .kinds import VERSIONED_KINDS, validate_fields
from .models import (
    ADD_ENTRY,
    ADOPT_ITEM,
    CLOSE_DELEGATION,
    CONFIRM_ENTRY,
    DELEGATE,
    LINK,
    MARK_STALE,
    RECEIVE_RESULT,
    RECORD_TOOL_REQUEST,
    RECORD_TOOL_RESULT,
    RETRACT_ENTRY,
    STAGE_OPERATION_TYPES,
    SUBMIT_RESULT,
    UPDATE_ENTRY,
    Author,
    Context,
    Entry,
    Event,
    EventSpec,
    Node,
    Operation,
    Rejection,
    allocate_id,
    supersession_chain,
)


def _op_add_entry(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    params = operation.parameters
    kind = params["kind"]
    fields = validate_fields(kind, params["fields"])
    entry_id = _as_int(params.get("id"))
    if entry_id is None:
        entry_id = allocate_id(ctx.root)
    dependencies = [int(item) for item in params.get("depends_on", [])]
    entry = Entry(
        id=entry_id,
        kind=kind,
        fields=fields,
        depends_on=dependencies,
        author=ctx.author,
        created_event=event_id,
    )
    ctx.target.entries[entry_id] = entry
    payload = {
        "type": ADD_ENTRY,
        "parameters": {
            "kind": kind,
            "fields": fields,
            "id": entry_id,
            "depends_on": dependencies,
        },
    }
    return [EventSpec(ADD_ENTRY, ctx.author, payload, event_id)]


def _op_update_entry(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    params = operation.parameters
    entry = ctx.target.entries[params["id"]]
    changes = params["fields"]
    if entry.kind in VERSIONED_KINDS:
        merged = validate_fields(entry.kind, {**entry.fields, **changes})
        new_id = _as_int(params.get("new_id"))
        if new_id is None:
            new_id = allocate_id(ctx.root)
        entry.validity = "superseded"
        replacement = Entry(
            id=new_id,
            kind=entry.kind,
            fields=merged,
            supersedes=entry.id,
            depends_on=list(entry.depends_on),
            author=ctx.author,
            created_event=event_id,
        )
        ctx.target.entries[new_id] = replacement
        payload = {
            "type": UPDATE_ENTRY,
            "parameters": {"id": entry.id, "fields": changes, "new_id": new_id},
        }
        specs = [EventSpec(UPDATE_ENTRY, ctx.author, payload, event_id)]
        specs.extend(stale_specs(ctx, entry.id, "superseded"))
        return specs
    entry.fields = validate_fields(entry.kind, {**entry.fields, **changes})
    entry.stale = False
    payload = {"type": UPDATE_ENTRY, "parameters": {"id": entry.id, "fields": changes}}
    return [EventSpec(UPDATE_ENTRY, ctx.author, payload, event_id)]


def _op_retract_entry(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    params = operation.parameters
    entry = ctx.target.entries[params["id"]]
    entry.validity = "retracted"
    payload = {"type": RETRACT_ENTRY, "parameters": {"id": entry.id, "reason": params["reason"]}}
    specs = [EventSpec(RETRACT_ENTRY, ctx.author, payload, event_id)]
    specs.extend(stale_specs(ctx, entry.id, "retracted"))
    return specs


def _op_link(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    params = operation.parameters
    entry = ctx.target.entries[params["id"]]
    dependencies = sorted(set(entry.depends_on) | {int(item) for item in params["depends_on"]})
    entry.depends_on = dependencies
    payload = {"type": LINK, "parameters": {"id": entry.id, "depends_on": dependencies}}
    return [EventSpec(LINK, ctx.author, payload, event_id)]


def _op_record_tool_request(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    params = operation.parameters
    payload = {
        "type": RECORD_TOOL_REQUEST,
        "parameters": {"tool_name": params["tool_name"], "parameters": params["parameters"]},
    }
    return [EventSpec(RECORD_TOOL_REQUEST, ctx.author, payload, event_id)]


def _op_record_tool_result(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    params = operation.parameters
    payload = {
        "type": RECORD_TOOL_RESULT,
        "parameters": {
            "tool_name": params["tool_name"],
            "parameters": params["parameters"],
            "status": params["status"],
            "output": params.get("output"),
            "error": params.get("error"),
        },
    }
    return [EventSpec(RECORD_TOOL_RESULT, ctx.author, payload, event_id)]


def _op_confirm_entry(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    """Clear the stale flag of an entry the model has reviewed."""
    entry = ctx.target.entries[operation.parameters["id"]]
    entry.stale = False
    payload = {"type": CONFIRM_ENTRY, "parameters": {"id": entry.id}}
    return [EventSpec(CONFIRM_ENTRY, ctx.author, payload, event_id)]


def _op_adopt_item(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    """The parent adopts one item of a result as an entry of its own."""
    params = operation.parameters
    result = ctx.target.entries[params["result_id"]]
    item_index = params["item"]
    item = result.fields["items"][item_index]
    entry_id = _as_int(params.get("entry_id"))
    if entry_id is None:
        entry_id = allocate_id(ctx.root)
    entry = Entry(
        id=entry_id,
        kind=item["kind"],
        fields=validate_fields(item["kind"], item["fields"]),
        depends_on=[result.id],
        author="child",
        created_event=event_id,
    )
    ctx.target.entries[entry_id] = entry
    adopted = list(result.fields.get("adopted", []))
    adopted.append(item_index)
    result.fields["adopted"] = adopted
    payload = {
        "type": ADOPT_ITEM,
        "parameters": {
            "result_id": result.id,
            "item": item_index,
            "entry_id": entry_id,
            "accept_conflict": bool(params.get("accept_conflict", False)),
        },
    }
    return [EventSpec(ADOPT_ITEM, ctx.author, payload, event_id)]


def _op_mark_stale(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    entry = ctx.target.entries[operation.parameters["id"]]
    entry.stale = True
    return []


HANDLERS: dict[str, Callable[[Context, Operation, str], list[EventSpec]]] = {
    ADD_ENTRY: _op_add_entry,
    UPDATE_ENTRY: _op_update_entry,
    RETRACT_ENTRY: _op_retract_entry,
    LINK: _op_link,
    CONFIRM_ENTRY: _op_confirm_entry,
    RECORD_TOOL_REQUEST: _op_record_tool_request,
    RECORD_TOOL_RESULT: _op_record_tool_result,
    MARK_STALE: _op_mark_stale,
    ADOPT_ITEM: _op_adopt_item,
    DELEGATE: _op_delegate,
    SUBMIT_RESULT: _op_submit_result,
    RECEIVE_RESULT: _op_receive_result,
    CLOSE_DELEGATION: _op_close_delegation,
}


def stale_specs(ctx: Context, affected_id: int, reason: str) -> list[EventSpec]:
    """Mark the entries that depend on the changed entry, or on what it supersedes."""
    if not ctx.derive_stale:
        return []
    affected = _affected_ids(ctx.target, affected_id)
    specs: list[EventSpec] = []
    for entry in list(ctx.target.entries.values()):
        if entry.validity != "valid" or entry.stale:
            continue
        if not affected.intersection(entry.depends_on):
            continue
        entry.stale = True
        payload = {
            "type": MARK_STALE,
            "parameters": {"id": entry.id, "reason": f"entry {affected_id} {reason}"},
        }
        specs.append(EventSpec(MARK_STALE, "system", payload, ctx.reserve_event_id()))
    return specs


def _affected_ids(node: Node, changed_id: int) -> set[int]:
    """The ids a change to an entry affects: the entry and everything it supersedes."""
    chain = supersession_chain(node, changed_id)
    if changed_id not in chain:
        return {changed_id}
    return set(chain[: chain.index(changed_id) + 1])


def apply_operation(
    context: Context, operation: Operation, index: int, clock: Callable[[], datetime]
) -> list[EventSpec]:
    """Apply one operation and append the events it produced."""
    handler = HANDLERS.get(operation.type)
    if handler is None:
        raise Rejection(
            STAGE_OPERATION_TYPES,
            "unknown_operation_type",
            f"unsupported operation type: {operation.type}",
            op_index=index,
            field="type",
        )
    event_id = context.reserve_event_id()
    timestamp = clock().isoformat()
    specs = handler(context, operation, event_id)
    for spec in specs:
        event = Event(
            event_id=spec.event_id,
            version_id=context.version,
            type=spec.event_type,
            author=spec.author,
            operation=spec.operation,
            result="success",
            timestamp=timestamp,
            proposal_id=context.proposal_id,
        )
        (spec.node or context.target).events.append(event)
    return specs


def apply_concrete_operation(
    node: Node,
    operation: Operation,
    event_id: str,
    author: Author,
    version: int,
    proposal_id: str,
    root: Node | None = None,
) -> None:
    """Apply one concrete operation to a node without emitting events. Used by replay."""
    handler = HANDLERS.get(operation.type)
    if handler is None:
        raise Rejection(
            "replay",
            "malformed_event",
            f"stored event {event_id} has an unknown operation type",
            field="operation",
        )
    context = Context(
        target=node,
        root=root if root is not None else node,
        version=version,
        author=author,
        proposal_id=proposal_id,
        derive_stale=True,
    )
    handler(context, operation, event_id)


def _as_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None
