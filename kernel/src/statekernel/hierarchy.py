"""Delegation between nodes: creating children, delivering results, closing work.

A child writes only its own node. A seed is copied into the child, with the parent
entry it came from, so the parent can tell whether the seed it sent has moved on
while the child was working. Results arrive as plain data: the parent adopts them
through its own entries, and an item whose seed moved on is flagged, never merged.

A delivery is one commit and two events: the child records what it sent, the parent
records what it received. Either log is enough to rebuild its own node.
"""

from __future__ import annotations

import re

from .delegation import (
    ResultData,
    _adopt_result,
    _as_int,
    _child_payload,
    _closed_result,
    _conflicts,
    _create_child,
    _data_payload,
    _delegation_entry,
    _parent_payload,
    _resolved_items,
    _seed_plan,
    delegation_entry,
    require_parent,
)
from .models import (
    CLOSE_DELEGATION,
    DELEGATE,
    RECEIVE_RESULT,
    STAGE_SEMANTICS,
    SUBMIT_RESULT,
    Context,
    EventSpec,
    Operation,
    Rejection,
    allocate_id,
)

CHILD_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

def _op_delegate(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    """Create a child node under the target and copy the seeds into it."""
    params = operation.parameters
    child_id = params["child_id"]
    delegation_id = _as_int(params.get("delegation_id"))
    if delegation_id is None:
        delegation_id = allocate_id(ctx.root)
    plan = _seed_plan(ctx, params)
    child = _create_child(ctx, params, plan, event_id)
    ctx.target.substates[child_id] = child
    ctx.target.entries[delegation_id] = _delegation_entry(
        delegation_id, child_id, params, event_id
    )
    payload = {
        "type": DELEGATE,
        "parameters": {
            "child_id": child_id,
            "brief": params["brief"],
            "group": params.get("group"),
            "profile": params.get("profile"),
            "delegation_id": delegation_id,
            "seeds": [{"from": from_id, "id": new_id} for from_id, new_id in plan],
        },
    }
    return [EventSpec(DELEGATE, "system", payload, event_id)]

def _op_submit_result(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    """The child delivers a result package; the parent adopts it as its own entry."""
    params = operation.parameters
    parent = require_parent(ctx.root, ctx.target.partition_id)
    delegation = delegation_entry(parent, ctx.target.partition_id)
    if delegation is None:
        raise Rejection(
            STAGE_SEMANTICS,
            "not_a_child",
            f"{ctx.target.partition_id} has no delegation",
            field="target_partition_id",
            expected="a delegated child",
        )
    result_id = _as_int(params.get("result_id"))
    if result_id is None:
        result_id = allocate_id(ctx.root)
    items = _resolved_items(ctx.target, params.get("items", []))
    conflicts = _conflicts(ctx.target, parent, items)
    data = ResultData(
        child_id=ctx.target.partition_id,
        delegation_id=delegation.id,
        status=params["status"],
        summary=params["summary"],
        items=items,
        conflicts=conflicts,
        result_id=result_id,
        delegation_status=params["status"],
    )
    _adopt_result(parent, data, event_id)
    return [
        EventSpec(SUBMIT_RESULT, ctx.author, _child_payload(data), event_id, node=ctx.target),
        EventSpec(RECEIVE_RESULT, "system", _parent_payload(data), event_id, node=parent),
    ]

def _op_receive_result(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    """The parent adopts a result the child delivered."""
    data = ResultData(**operation.parameters)
    _adopt_result(ctx.target, data, event_id)
    return []

def _op_close_delegation(ctx: Context, operation: Operation, event_id: str) -> list[EventSpec]:
    """Close a delegation, optionally collecting what the child produced."""
    params = operation.parameters
    delegation = ctx.target.entries.get(params["id"])
    if delegation is None:
        return []
    status = params["status"]
    collect = bool(params.get("collect", status == "timed_out"))
    child_id = delegation.fields["child_id"]
    result_id = _as_int(params.get("result_id"))
    if collect and result_id is None:
        result_id = allocate_id(ctx.root)
    data = _closed_result(ctx, delegation, status, collect, result_id)
    if collect and result_id is not None:
        _adopt_result(ctx.target, data, event_id)
    delegation.fields["status"] = status
    delegation.fields["result_id"] = result_id
    child_payload = {
        "type": CLOSE_DELEGATION,
        "parameters": {
            "id": delegation.id,
            "status": status,
            "collect": collect,
            "result_id": result_id,
        },
    }
    parent_payload = {"type": RECEIVE_RESULT, "parameters": _data_payload(data)}
    child_node = ctx.target.substates.get(child_id)
    return [
        EventSpec(CLOSE_DELEGATION, ctx.author, child_payload, event_id, node=child_node),
        EventSpec(RECEIVE_RESULT, "system", parent_payload, event_id, node=ctx.target),
    ]
