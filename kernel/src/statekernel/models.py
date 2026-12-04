"""Data model for the state kernel.

Guarantees:
- Every model forbids unknown fields and validates types strictly at runtime.
- The kernel holds one node: its entries, its log and its hashes are the whole
  state.
- ``genesis`` holds the plain-data state of the node at version 0, so replay never
  has to guess what the node looked like before its first event.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Author = Literal["model", "tool", "user", "system"]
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


class StrictModel(BaseModel):
    """Base for every model: unknown fields are rejected, types are exact."""

    model_config = ConfigDict(extra="forbid", strict=True)


class EntryRef(StrictModel):
    """A proposal-local name for an entry created earlier in the same proposal."""

    ref: str


class Entry(StrictModel):
    """One domain object (goal, fact or task) held by the node."""

    id: int
    kind: str
    fields: dict[str, Any]
    validity: EntryValidity = "valid"
    supersedes: int | None = None
    depends_on: list[int] = Field(default_factory=list)
    stale: bool = False
    author: Author
    created_event: str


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
    version: int
    author: Author
    proposal_id: str
    event_seq: int = 0

    def reserve_event_id(self) -> str:
        """Reserve the next event id for this version."""
        self.event_seq += 1
        return f"ev_{self.version}_{self.event_seq:04d}"


@dataclass
class EventSpec:
    """An event an operation produced, ready to be appended to the node's log."""

    event_type: str
    author: Author
    operation: dict[str, Any]
    event_id: str


class Proposal(StrictModel):
    """A batch of operations to apply to the node."""

    proposal_id: str
    operations: list[Operation] = Field(min_length=1)
    base_version: int | None = None
    author: Author = "model"


class PolicyDecision(StrictModel):
    """The verdict of the host policy hook."""

    decision: Literal["allow", "deny"]
    reason: str | None = None


class Node(StrictModel):
    """The one node the kernel holds: entries, the log and the versions."""

    partition_id: str
    version: int = 0
    genesis: dict[str, Any] = Field(default_factory=dict)
    entries: dict[int, Entry] = Field(default_factory=dict)
    events: list[Event] = Field(default_factory=list)
    version_index: dict[int, str] = Field(default_factory=dict)
    next_id: int = 1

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


class ToolResult(StrictModel):
    """One recorded tool result: the id a fact may name, the tool and the status."""

    event_id: str
    tool_name: str
    status: str


class ToolReply(StrictModel):
    """What the state tool answers: whether it worked, and the text for the model."""

    ok: bool
    text: str


class PromptView(StrictModel):
    """The render-ready projection of a node."""

    partition_id: str
    current_version: int
    active_goals: list[Entry]
    relevant_facts: list[Entry]
    queued_tasks: list[Entry]
    recent_operations: list[VersionSummary]
    tool_results: list[ToolResult] = Field(default_factory=list)
    entry_validities: dict[int, str] = Field(default_factory=dict)
    show_stale: bool = True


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

    def with_op_index(self, index: int) -> Rejection:
        """The rejection, carrying the index of the operation that caused it."""
        if self.op_index is None:
            self.op_index = index
        return self


def canonical_json(data: Any) -> str:
    """Canonical JSON encoding: sorted keys, compact separators."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def entry_payload(entries: dict[int, Entry]) -> dict[str, Any]:
    """Plain-data projection of the node's own entries, ordered by id."""
    return {
        str(entry_id): entries[entry_id].model_dump(mode="json") for entry_id in sorted(entries)
    }


def state_hash(node: Node) -> str:
    """sha256 of the node's own entries."""
    payload = canonical_json(entry_payload(node.entries))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def snapshot_node(node: Node) -> dict[str, Any]:
    """Plain-data snapshot of the node, used to build genesis."""
    return {
        "entries": entry_payload(node.entries),
        "next_id": node.next_id,
    }


def max_entry_id(node: Node) -> int:
    """The largest entry id in the node."""
    return max(node.entries, default=0)


def allocate_id(node: Node) -> int:
    """Take the next id from the node's single counter."""
    entry_id = node.next_id
    node.next_id += 1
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
