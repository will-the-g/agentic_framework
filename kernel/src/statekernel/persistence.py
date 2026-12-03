"""Saving a node and loading it back.

The file holds canonical JSON: the schema version and the whole node. It is
written to a temporary file and renamed over the target, so a crash never leaves
half a file. A file is only loaded when the kernel can trust it: the schema
version has to be one it knows, the node has to be valid, and the log has to
verify against the state it rebuilds.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import Node, Rejection, canonical_json
from .replay import verify

SCHEMA_VERSION = 1
STAGE_PERSISTENCE = "persistence"
STAGE_REPLAY = "replay"
TEMP_SUFFIX = ".tmp"


def save_node(node: Node, path: str | Path) -> None:
    """Write the node to a file, so that a crash never leaves half a file."""
    target = Path(path)
    temporary = target.with_name(target.name + TEMP_SUFFIX)
    payload = {"schema_version": SCHEMA_VERSION, "node": node.model_dump(mode="json")}
    try:
        temporary.write_text(canonical_json(payload), encoding="utf-8")
        os.replace(temporary, target)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def load_node(path: str | Path) -> Node:
    """Read a node from a file, refusing a file the kernel cannot trust."""
    target = Path(path)
    raw = _read(target)
    version = raw.get("schema_version")
    if version != SCHEMA_VERSION:
        raise Rejection(
            STAGE_PERSISTENCE,
            "unknown_schema_version",
            f"schema version {version!r} is not {SCHEMA_VERSION}",
            field="schema_version",
            expected=str(SCHEMA_VERSION),
        )
    node = _node_from_payload(raw.get("node"))
    mismatched = verify(node)
    if mismatched:
        raise Rejection(
            STAGE_REPLAY,
            "log_inconsistent",
            f"the log does not verify at versions {mismatched}",
            field="version_index",
            expected="a log that verifies",
        )
    return node


def _read(path: Path) -> dict[str, Any]:
    """The stored payload, refused when it is not a JSON object."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Rejection(
            STAGE_PERSISTENCE,
            "malformed_file",
            f"the file cannot be read: {error}",
            field="node",
        ) from error
    if not isinstance(raw, dict):
        raise Rejection(
            STAGE_PERSISTENCE,
            "malformed_file",
            "the file does not hold a JSON object",
            field="node",
        )
    return raw


def _node_from_payload(payload: Any) -> Node:
    """The node in a stored payload, with the ids read back as integers."""
    if not isinstance(payload, dict):
        raise Rejection(
            STAGE_PERSISTENCE,
            "malformed_node",
            "the file does not hold a node",
            field="node",
            expected="a node",
        )
    try:
        return Node.model_validate(_with_integer_keys(payload))
    except (ValidationError, ValueError) as error:
        raise Rejection(
            STAGE_PERSISTENCE,
            "malformed_node",
            f"the stored node is not valid: {error}",
            field="node",
            expected="a valid node",
        ) from error


def _with_integer_keys(payload: dict[str, Any]) -> dict[str, Any]:
    """The payload with the keys of the id-keyed maps read back as integers."""
    restored = dict(payload)
    for name in ("entries", "version_index"):
        value = restored.get(name)
        if isinstance(value, dict):
            restored[name] = {int(key): item for key, item in value.items()}
    return restored
