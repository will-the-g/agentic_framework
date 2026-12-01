"""Rebuilding a node from its genesis snapshot and its event log.

Replay uses nothing but the stored genesis and the stored events, so a rebuilt node
is a function of the log alone. A version that the node does not know about is
rejected rather than answered with nothing.
"""

from __future__ import annotations

import copy
from typing import Any

from .models import Entry, Node, Rejection, max_entry_id, state_hash
from .runtime import apply_stored_event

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
    return _sync_next_id(_rebuild(node, target_version))


def _rebuild(node: Node, max_version: int) -> Node:
    rebuilt = _materialize(node.partition_id, node.genesis)
    for version in sorted(v for v in node.version_index if 0 < v <= max_version):
        for event in node.events:
            if event.version_id == version:
                apply_stored_event(rebuilt, event)
        rebuilt.version = version
        rebuilt.version_index[version] = state_hash(rebuilt)
    for partition_id, child in node.substates.items():
        if partition_id in rebuilt.substates:
            rebuilt.substates[partition_id] = _rebuild(child, max_version)
    return rebuilt


def _materialize(partition_id: str, snapshot: dict[str, Any]) -> Node:
    """Build a node from a plain-data snapshot of itself and its subtree."""
    data = copy.deepcopy(snapshot)
    entries = {
        int(entry_id): Entry.model_validate(raw)
        for entry_id, raw in data.get("entries", {}).items()
    }
    substates = {
        child_id: _materialize(child_id, child) for child_id, child in data.get("substates", {}).items()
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
