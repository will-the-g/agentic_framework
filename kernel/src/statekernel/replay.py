"""Rebuilding a node from its genesis snapshot and its event log.

Replay uses nothing but the stored genesis and the stored events, so a rebuilt node
is a function of the log alone. A version that the node does not know about is
rejected rather than answered with nothing.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import ValidationError

from .models import Entry, Event, Node, Operation, Rejection, max_entry_id, state_hash
from .ops import apply_concrete_operation

STAGE_REPLAY = "replay"


def replay(node: Node, target_version: int) -> Node:
    """Rebuild a node as it stood at a version, from its genesis and its events."""
    if target_version not in node.version_index:
        raise Rejection(
            STAGE_REPLAY,
            "unknown_version",
            f"version {target_version} does not exist",
            field="version",
            expected=f"one of {sorted(node.version_index)}",
        )
    validate_stored_events(node)
    return _sync_next_id(_rebuild(node, target_version))


def validate_stored_events(node: Node) -> None:
    """Check that every event in the log can be replayed."""
    for event in node.events:
        validated_payload(event)


def validated_payload(event: Event) -> dict[str, Any]:
    """The concrete operation of a stored event, after checking the event itself."""
    try:
        Event.model_validate(event.model_dump())
    except ValidationError as error:
        raise Rejection(
            STAGE_REPLAY, "malformed_event", f"stored event is not valid: {error}", field="event"
        ) from error
    payload = event.operation
    if not isinstance(payload, dict) or not isinstance(payload.get("type"), str):
        raise Rejection(
            STAGE_REPLAY,
            "malformed_event",
            f"stored event {event.event_id} does not carry a concrete operation",
            field="operation",
        )
    if not isinstance(payload.get("parameters"), dict):
        raise Rejection(
            STAGE_REPLAY,
            "malformed_event",
            f"stored event {event.event_id} does not carry operation parameters",
            field="operation",
        )
    if payload["type"] != event.type:
        raise Rejection(
            STAGE_REPLAY,
            "malformed_event",
            f"stored event {event.event_id} disagrees with its operation",
            field="operation",
        )
    return payload


def _rebuild(node: Node, max_version: int, root: Node | None = None) -> Node:
    """Rebuild a node and its children as they stood at each version."""
    rebuilt = _materialize(node.partition_id, node.genesis)
    tree_root = root if root is not None else rebuilt
    versions = sorted(v for v in node.version_index if 0 < v <= max_version)
    for version in versions:
        for event in node.events:
            if event.version_id == version:
                _apply_event(rebuilt, event, tree_root)
                rebuilt.events.append(event.model_copy(deep=True))
        for partition_id, child in node.substates.items():
            if partition_id in rebuilt.substates:
                rebuilt.substates[partition_id] = _rebuild(child, version, tree_root)
        rebuilt.version = version
        rebuilt.version_index[version] = state_hash(rebuilt)
        _sync_next_id(rebuilt)
    if not versions:
        for partition_id, child in node.substates.items():
            if partition_id in rebuilt.substates:
                rebuilt.substates[partition_id] = _rebuild(child, max_version, tree_root)
        _sync_next_id(rebuilt)
    return rebuilt


def _apply_event(node: Node, event: Event, root: Node) -> None:
    payload = validated_payload(event)
    operation = Operation(type=payload["type"], parameters=payload["parameters"])
    apply_concrete_operation(
        node,
        operation,
        event.event_id,
        event.author,
        event.version_id,
        event.proposal_id,
        root,
    )


def _materialize(partition_id: str, snapshot: dict[str, Any]) -> Node:
    """Build a node from a plain-data snapshot of itself and its subtree."""
    data = copy.deepcopy(snapshot)
    entries = {
        int(entry_id): Entry.model_validate(raw)
        for entry_id, raw in data.get("entries", {}).items()
    }
    substates = {
        child_id: _materialize(child_id, child)
        for child_id, child in data.get("substates", {}).items()
    }
    return Node(
        partition_id=partition_id,
        genesis=data,
        entries=entries,
        substates=substates,
        next_id=int(data.get("next_id", 1)),
    )


def _sync_next_id(node: Node) -> Node:
    """Keep the id counter above every id in the subtree."""
    node.next_id = max(node.next_id, max_entry_id(node) + 1)
    for child in node.substates.values():
        _sync_next_id(child)
    return node
