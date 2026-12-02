"""Data model for the state kernel.

Guarantees:
- Every model forbids unknown fields and validates types strictly at runtime.
- A node is recursive and has the same shape at every level of the tree.
- ``genesis`` holds the plain-data state of a node at version 0, so replay never
  has to guess what the node looked like before its first event.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Author = Literal["model", "tool", "user", "system", "child"]
EntryValidity = Literal["valid", "superseded", "retracted"]
EventResult = Literal["success", "conflict", "error_detected"]

STAGE_STRUCTURE = "structure"
STAGE_OPERATION_TYPES = "operation_types"
STAGE_PARAMETERS = "parameters"
STAGE_REFERENCES = "references"
STAGE_SEMANTICS = "semantics"
STAGE_POLICY = "policy"

ADD_ENTRY = "add_entry"
UPDATE_ENTRY = "update_entry"
RETRACT_ENTRY = "retract_entry"
LINK = "link"
CONFIRM_ENTRY = "confirm_entry"
RECORD_TOOL_REQUEST = "record_tool_request"
RECORD_TOOL_RESULT = "record_tool_result"
MARK_STALE = "mark_stale"
DELEGATE = "delegate"
SUBMIT_RESULT = "submit_result"
CLOSE_DELEGATION = "close_delegation"
RECEIVE_RESULT = "receive_result"
ADOPT_ITEM = "adopt_item"


class StrictModel(BaseModel):
    """Base for every model: unknown fields are rejected, types are exact."""

    model_config = ConfigDict(extra="forbid", strict=True)


class EntryRef(StrictModel):
    """A proposal-local name for an entry created earlier in the same proposal."""

    ref: str


class Entry(StrictModel):
    """One domain object (goal, fact or task) held by a node."""

    id: int
    kind: str
    fields: dict[str, Any]
    validity: EntryValidity = "valid"
    supersedes: int | None = None
    depends_on: list[int] = Field(default_factory=list)
    stale: bool = False
    author: Author
    created_event: str
    seeded_from: int | None = None


class Event(StrictModel):
    """An append-only record of one applied operation."""

    event_id: str
    version_id: int
    type: str
    author: Author
    operation: dict[str, Any]
    result: EventResult = "success"
    timestamp: str
    proposal_id: str


class Operation(StrictModel):
    """A requested change; ``parameters`` are checked by the validators."""

    type: str
    parameters: dict[str, Any]


@dataclass
class Context:
    """Everything an operation handler needs while a proposal is being applied."""

    target: Node
    root: Node
    version: int
    author: Author
    proposal_id: str
    derive_stale: bool
    event_seq: int = 0

    def reserve_event_id(self) -> str:
        """Reserve the next event id for this version."""
        self.event_seq += 1
        return f"ev_{self.version}_{self.event_seq:04d}"


@dataclass
class EventSpec:
    """An event an operation produced, ready to be appended to a node's log."""

    event_type: str
    author: Author
    operation: dict[str, Any]
    event_id: str
    node: Node | None = None


class Proposal(StrictModel):
    """A batch of operations to apply to one node."""

    proposal_id: str
    target_partition_id: str | None = None
    operations: list[Operation] = Field(min_length=1)
    base_version: int | None = None
    author: Author = "model"
    source_partition_id: str | None = None


class PolicyDecision(StrictModel):
    """The verdict of the host policy hook."""

    decision: Literal["allow", "deny"]
    reason: str | None = None


class Node(StrictModel):
    """A partition of the state tree; the same shape at every level."""

    partition_id: str
    version: int = 0
    genesis: dict[str, Any] = Field(default_factory=dict)
    entries: dict[int, Entry] = Field(default_factory=dict)
    events: list[Event] = Field(default_factory=list)
    version_index: dict[int, str] = Field(default_factory=dict)
    substates: dict[str, Node] = Field(default_factory=dict)
    next_id: int = 1
    profile: str | None = None

    @model_validator(mode="after")
    def _seed_genesis(self) -> Node:
        """Freeze the version-0 snapshot and hash, and keep the id counter ahead."""
        self.next_id = max(self.next_id, max_entry_id(self) + 1)
        if not self.genesis:
            self.genesis = snapshot_node(self)
        if 0 not in self.version_index:
            self.version_index[0] = state_hash(self)
        return self


class VersionSummary(StrictModel):
    """One version of a node and the outcome of its events."""

    version_id: int
    result: EventResult


class PromptView(StrictModel):
    """The render-ready projection of a node."""

    partition_id: str
    current_version: int
    active_goals: list[Entry]
    relevant_facts: list[Entry]
    queued_tasks: list[Entry]
    delegations: list[Entry]
    results: list[Entry]
    recent_operations: list[VersionSummary]
    entry_validities: dict[int, str] = Field(default_factory=dict)
    delegation: Entry | None = None


class Rejection(Exception):
    """A proposal was refused; carries the stage and the rule that refused it."""

    def __init__(
        self,
        stage: str,
        rule: str,
        message: str,
        op_index: int | None = None,
        field: str | None = None,
        expected: str | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.rule = rule
        self.message = message
        self.op_index = op_index
        self.field = field
        self.expected = expected
        self.feedback: str | None = None

    def __repr__(self) -> str:
        return (
            f"Rejection(stage={self.stage!r}, rule={self.rule!r}, op_index={self.op_index!r}, "
            f"field={self.field!r}, message={self.message!r})"
        )


def canonical_json(data: Any) -> str:
    """Canonical JSON encoding: sorted keys, compact separators."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def entry_payload(entries: dict[int, Entry]) -> dict[str, Any]:
    """Plain-data projection of a node's own entries, ordered by id."""
    return {
        str(entry_id): entries[entry_id].model_dump(mode="json") for entry_id in sorted(entries)
    }


def state_hash(node: Node) -> str:
    """sha256 of a node's own entries and, recursively, of its children."""
    if not node.substates:
        payload = canonical_json(entry_payload(node.entries))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    tree = {
        "entries": entry_payload(node.entries),
        "children": {pid: state_hash(child) for pid, child in sorted(node.substates.items())},
    }
    return hashlib.sha256(canonical_json(tree).encode("utf-8")).hexdigest()


def snapshot_node(node: Node) -> dict[str, Any]:
    """Plain-data snapshot of a node and its subtree, used to build genesis."""
    return {
        "entries": entry_payload(node.entries),
        "substates": {pid: snapshot_node(child) for pid, child in sorted(node.substates.items())},
        "next_id": node.next_id,
    }


def max_entry_id(node: Node) -> int:
    """The largest entry id anywhere in the subtree."""
    highest = max(node.entries, default=0)
    for child in node.substates.values():
        highest = max(highest, max_entry_id(child))
    return highest


def allocate_id(root: Node) -> int:
    """Take the next id from the single counter on the root."""
    entry_id = root.next_id
    root.next_id += 1
    return entry_id


def supersession_chain(node: Node, entry_id: int) -> list[int]:
    """The ids of the supersession chain an entry belongs to, oldest first.

    The chain runs from the oldest version of the entry through the given id to the
    newest version, so a caller can ask for the ancestors of an id (everything before
    it) or for the current version of an id (the last one).
    """
    chain = [entry_id]
    current = node.entries.get(entry_id)
    while current is not None and current.supersedes is not None:
        if current.supersedes in chain:
            break
        chain.append(current.supersedes)
        current = node.entries.get(current.supersedes)
    chain.reverse()
    while True:
        successor = next(
            (entry.id for entry in node.entries.values() if entry.supersedes == chain[-1]), None
        )
        if successor is None or successor in chain:
            return chain
        chain.append(successor)


def find_partition(root: Node, partition_id: str) -> Node | None:
    """Find a partition anywhere in the tree."""
    if root.partition_id == partition_id:
        return root
    for child in root.substates.values():
        found = find_partition(child, partition_id)
        if found is not None:
            return found
    return None


def resolve_target(root: Node, partition_id: str | None) -> Node | None:
    """The node a proposal targets, or None when the partition does not exist."""
    if partition_id is None:
        return root
    return find_partition(root, partition_id)


def list_partitions(node: Node) -> list[str]:
    """The ids of the direct children of a node."""
    return sorted(node.substates)


def attach_child(parent: Node, child: Node) -> None:
    """Attach a child partition as part of the version-0 setup of the parent."""
    parent.substates[child.partition_id] = child
    parent.genesis.setdefault("substates", {})[child.partition_id] = child.genesis
    parent.next_id = max(parent.next_id, max_entry_id(parent) + 1)
    parent.version_index[0] = state_hash(parent)
