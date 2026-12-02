"""The delegation subtree: building a child, seeding it and carrying its result back."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .kinds import DELEGATION, RESULT, validate_fields
from .models import (
    RECEIVE_RESULT,
    STAGE_SEMANTICS,
    SUBMIT_RESULT,
    Context,
    Entry,
    Node,
    Rejection,
    allocate_id,
    supersession_chain,
)


@dataclass(frozen=True)
class ResultData:
    """What a result package carries, from the child to the parent."""

    child_id: str
    delegation_id: int
    status: str
    summary: str
    items: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]
    result_id: int | None
    delegation_status: str

def find_parent(root: Node, partition_id: str) -> Node | None:
    """The parent of a partition, if it has one."""
    for child in root.substates.values():
        if child.partition_id == partition_id:
            return root
        found = find_parent(child, partition_id)
        if found is not None:
            return found
    return None

def require_parent(root: Node, partition_id: str) -> Node:
    """The parent of a partition; refuses a node that was never delegated."""
    parent = find_parent(root, partition_id)
    if parent is None:
        raise Rejection(
            STAGE_SEMANTICS,
            "not_a_child",
            f"{partition_id} is not a delegated child",
            field="target_partition_id",
            expected="a delegated child",
        )
    return parent

def delegation_entry(parent: Node, child_id: str) -> Entry | None:
    """The delegation entry a parent holds for a child, if there is one."""
    for entry in parent.entries.values():
        if entry.kind == DELEGATION and entry.fields.get("child_id") == child_id:
            return entry
    return None

def barrier_status(node: Node, group: str | None) -> dict[str, list[int]]:
    """The delegations of a node in a group, split into pending and done."""
    pending: list[int] = []
    done: list[int] = []
    for entry_id in sorted(node.entries):
        entry = node.entries[entry_id]
        if entry.kind != DELEGATION or entry.fields.get("group") != group:
            continue
        if entry.fields.get("status") == "pending":
            pending.append(entry_id)
        else:
            done.append(entry_id)
    return {"pending": pending, "done": done}

def _closed_result(
    ctx: Context, delegation: Entry, status: str, collect: bool, result_id: int | None
) -> ResultData:
    """The result package a closed delegation leaves behind."""
    child_id = delegation.fields["child_id"]
    items = _child_items(ctx.target.substates.get(child_id)) if collect else []
    return ResultData(
        child_id=child_id,
        delegation_id=delegation.id,
        status="partial",
        summary=f"the delegation to {child_id} was closed",
        items=items,
        conflicts=[],
        result_id=result_id,
        delegation_status=status,
    )

def _delegation_entry(
    delegation_id: int, child_id: str, params: dict[str, Any], event_id: str
) -> Entry:
    """The parent's entry recording the delegation."""
    return Entry(
        id=delegation_id,
        kind=DELEGATION,
        fields=validate_fields(
            DELEGATION,
            {
                "child_id": child_id,
                "brief": params["brief"],
                "group": params.get("group"),
            },
        ),
        author="system",
        created_event=event_id,
    )

def _create_child(
    ctx: Context, params: dict[str, Any], plan: list[tuple[int, int]], event_id: str
) -> Node:
    """The child node, with the seeds copied into it."""
    return Node(
        partition_id=params["child_id"],
        entries=_seed_entries(ctx, plan, event_id),
        profile=params.get("profile"),
    )

def _seed_plan(ctx: Context, params: dict[str, Any]) -> list[tuple[int, int]]:
    """The seeds to copy: the parent entry id and the id the copy gets."""
    plan: list[tuple[int, int]] = []
    for seed in params.get("seeds", []):
        if isinstance(seed, dict):
            plan.append((seed["from"], seed["id"]))
        else:
            plan.append((seed, allocate_id(ctx.root)))
    return plan

def _seed_entries(ctx: Context, plan: list[tuple[int, int]], event_id: str) -> dict[int, Entry]:
    """The copies of the seeds, each remembering the parent entry it came from."""
    entries: dict[int, Entry] = {}
    for from_id, new_id in plan:
        source = ctx.target.entries[from_id]
        entries[new_id] = Entry(
            id=new_id,
            kind=source.kind,
            fields=dict(source.fields),
            seeded_from=from_id,
            author="system",
            created_event=event_id,
        )
    return entries

def _resolved_items(node: Node, item_ids: list[Any]) -> list[dict[str, Any]]:
    """The items a child delivers: plain data with the child entry they came from."""
    items: list[dict[str, Any]] = []
    for item_id in item_ids:
        if isinstance(item_id, dict):
            items.append(item_id)
            continue
        entry = node.entries[item_id]
        items.append(
            {"kind": entry.kind, "fields": dict(entry.fields), "child_entry_id": entry.id}
        )
    return items

def _child_items(child: Node | None) -> list[dict[str, Any]]:
    """The entries a child produced itself, not the ones seeded into it."""
    if child is None:
        return []
    return [
        {"kind": entry.kind, "fields": dict(entry.fields), "child_entry_id": entry.id}
        for entry in child.entries.values()
        if entry.validity == "valid" and entry.seeded_from is None
    ]

def _conflicts(child: Node, parent: Node, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The items whose seed moved on in the parent while the child was working."""
    conflicts: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        origin = _origin_entry(child, item["child_entry_id"])
        if origin is None or origin.seeded_from is None:
            continue
        parent_entry = parent.entries.get(origin.seeded_from)
        if parent_entry is None or parent_entry.validity == "valid":
            continue
        reason = "seed_retracted" if parent_entry.validity == "retracted" else "seed_superseded"
        conflicts.append({"item": index, "parent_entry": origin.seeded_from, "reason": reason})
    return conflicts

def _origin_entry(node: Node, entry_id: int) -> Entry | None:
    """The oldest entry in the chain of an entry: the seed it was copied from."""
    chain = supersession_chain(node, entry_id)
    return node.entries.get(chain[0])

def _adopt_result(parent: Node, data: ResultData, event_id: str) -> None:
    """The parent's own entry for a result, and the delegation it belongs to."""
    if data.result_id is not None:
        _ensure_result_entry(parent, data, event_id)
    delegation = parent.entries[data.delegation_id]
    delegation.fields["status"] = data.delegation_status
    delegation.fields["result_id"] = data.result_id

def _ensure_result_entry(parent: Node, data: ResultData, event_id: str) -> None:
    """The result entry, unless the parent's own log already made it."""
    result_id = data.result_id
    if result_id is None:
        return
    existing = parent.entries.get(result_id)
    if existing is not None and existing.kind == RESULT:
        return
    parent.entries[result_id] = Entry(
        id=result_id,
        kind=RESULT,
        fields=validate_fields(
            RESULT,
            {
                "child_id": data.child_id,
                "delegation_id": data.delegation_id,
                "status": data.status,
                "summary": data.summary,
                "items": data.items,
                "conflicts": data.conflicts,
            },
        ),
        author="system",
        created_event=event_id,
    )

def _data_payload(data: ResultData) -> dict[str, Any]:
    """The parameters of a result, as they are stored."""
    return {
        "child_id": data.child_id,
        "delegation_id": data.delegation_id,
        "status": data.status,
        "summary": data.summary,
        "items": data.items,
        "conflicts": data.conflicts,
        "result_id": data.result_id,
        "delegation_status": data.delegation_status,
    }

def _child_payload(data: ResultData) -> dict[str, Any]:
    """What the child records when it delivers a result."""
    return {
        "type": SUBMIT_RESULT,
        "parameters": {
            "summary": data.summary,
            "status": data.status,
            "items": data.items,
            "result_id": data.result_id,
            "delegation_id": data.delegation_id,
        },
    }

def _parent_payload(data: ResultData) -> dict[str, Any]:
    """What the parent records when it receives a result."""
    return {"type": RECEIVE_RESULT, "parameters": _data_payload(data)}

def _as_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None
