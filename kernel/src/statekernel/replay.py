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


def verify(node: Node) -> list[int]:
    """The versions whose stored hash is not the hash the log rebuilds to.

    An empty list means the log is consistent: every version rebuilds to the hash
    the node stores for it. A log that cannot be replayed at all is refused
    instead of being reported.
    """
    validate_stored_events(node)
    rebuilt = _materialize(node.partition_id, node.genesis)
    computed = {0: state_hash(rebuilt)}
    for version in sorted(v for v in node.version_index if v > 0):
        _apply_version(rebuilt, node, version)
        computed[version] = state_hash(rebuilt)
    return [
        version
        for version in sorted(node.version_index)
        if node.version_index[version] != computed.get(version)
    ]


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


def _rebuild(node: Node, max_version: int) -> Node:
    """Rebuild a node as it stood at each version."""
    rebuilt = _materialize(node.partition_id, node.genesis)
    versions = sorted(v for v in node.version_index if 0 < v <= max_version)
    for version in versions:
        _apply_version(rebuilt, node, version)
        rebuilt.version_index[version] = state_hash(rebuilt)
    return rebuilt


def _apply_version(rebuilt: Node, node: Node, version: int) -> None:
    """Apply the events of one version to the rebuilt node."""
    for event in node.events:
        if event.version_id == version:
            _apply_event(rebuilt, event)
            rebuilt.events.append(event.model_copy(deep=True))
    rebuilt.version = version
    _sync_next_id(rebuilt)


def _apply_event(node: Node, event: Event) -> None:
    payload = validated_payload(event)
    operation = Operation(type=payload["type"], parameters=payload["parameters"])
    apply_concrete_operation(
        node,
        operation,
        event.event_id,
        event.author,
        event.version_id,
        event.proposal_id,
    )


def _materialize(partition_id: str, snapshot: dict[str, Any]) -> Node:
    """Build a node from a plain-data snapshot of itself."""
    data = copy.deepcopy(snapshot)
    entries = {
        int(entry_id): Entry.model_validate(raw)
        for entry_id, raw in data.get("entries", {}).items()
    }
    return Node(
        partition_id=partition_id,
        genesis=data,
        entries=entries,
        next_id=int(data.get("next_id", 1)),
    )


def _sync_next_id(node: Node) -> Node:
    """Keep the id counter above every id in the node."""
    node.next_id = max(node.next_id, max_entry_id(node) + 1)
    return node
