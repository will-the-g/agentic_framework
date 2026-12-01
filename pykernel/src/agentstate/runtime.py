"""Applying proposals: id allocation, the single pass, and an atomic commit.

A proposal is applied to a deep copy of the tree. The copy becomes authoritative
only when every operation has been applied and the host policy has allowed it, so a
rejected proposal leaves the live state and the event log untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import ValidationError

from .kinds import FACT, validate_fields
from .models import (
    Author,
    Entry,
    Event,
    Node,
    Operation,
    PolicyDecision,
    Proposal,
    Rejection,
    max_entry_id,
    state_hash,
)
from .validation import (
    ADD_ENTRY,
    LINK,
    MARK_STALE,
    RECORD_TOOL_REQUEST,
    RECORD_TOOL_RESULT,
    RETRACT_ENTRY,
    STAGE_OPERATION_TYPES,
    STAGE_POLICY,
    STAGE_REFERENCES,
    UPDATE_ENTRY,
    check_references,
    check_semantics,
    validate_operation_types,
    validate_parameters,
    validate_structure,
)

Clock = Callable[[], datetime]
Policy = Callable[[Proposal, Node], PolicyDecision]


def system_clock() -> datetime:
    """The default clock: wall time, UTC."""
    return datetime.now(timezone.utc)


def allow_all(_proposal: Proposal, _node: Node) -> PolicyDecision:
    """The default policy: allow everything."""
    return PolicyDecision(decision="allow")


@dataclass
class _Context:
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
class _EventSpec:
    """An event that an operation produced, ready to be appended to the log."""

    event_type: str
    author: Author
    operation: dict[str, Any]
    event_id: str


def _op_add_entry(ctx: _Context, operation: Operation, event_id: str) -> list[_EventSpec]:
    params = operation.parameters
    kind = params["kind"]
    fields = validate_fields(kind, params["fields"])
    entry_id = _as_int(params.get("id"))
    if entry_id is None:
        entry_id = _allocate_id(ctx.root)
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
    return [_EventSpec(ADD_ENTRY, ctx.author, payload, event_id)]


def _op_update_entry(ctx: _Context, operation: Operation, event_id: str) -> list[_EventSpec]:
    params = operation.parameters
    entry = ctx.target.entries[params["id"]]
    changes = params["fields"]
    if entry.kind == FACT:
        merged = validate_fields(entry.kind, {**entry.fields, **changes})
        new_id = _as_int(params.get("new_id"))
        if new_id is None:
            new_id = _allocate_id(ctx.root)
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
        specs = [_EventSpec(UPDATE_ENTRY, ctx.author, payload, event_id)]
        specs.extend(_stale_specs(ctx, entry.id, "superseded"))
        return specs
    entry.fields = validate_fields(entry.kind, {**entry.fields, **changes})
    payload = {"type": UPDATE_ENTRY, "parameters": {"id": entry.id, "fields": changes}}
    return [_EventSpec(UPDATE_ENTRY, ctx.author, payload, event_id)]


def _op_retract_entry(ctx: _Context, operation: Operation, event_id: str) -> list[_EventSpec]:
    params = operation.parameters
    entry = ctx.target.entries[params["id"]]
    entry.validity = "retracted"
    payload = {"type": RETRACT_ENTRY, "parameters": {"id": entry.id, "reason": params["reason"]}}
    specs = [_EventSpec(RETRACT_ENTRY, ctx.author, payload, event_id)]
    specs.extend(_stale_specs(ctx, entry.id, "retracted"))
    return specs


def _op_link(ctx: _Context, operation: Operation, event_id: str) -> list[_EventSpec]:
    params = operation.parameters
    entry = ctx.target.entries[params["id"]]
    dependencies = sorted(set(entry.depends_on) | {int(item) for item in params["depends_on"]})
    entry.depends_on = dependencies
    payload = {"type": LINK, "parameters": {"id": entry.id, "depends_on": dependencies}}
    return [_EventSpec(LINK, ctx.author, payload, event_id)]


def _op_record_tool_request(
    ctx: _Context, operation: Operation, event_id: str
) -> list[_EventSpec]:
    params = operation.parameters
    payload = {
        "type": RECORD_TOOL_REQUEST,
        "parameters": {"tool_name": params["tool_name"], "parameters": params["parameters"]},
    }
    return [_EventSpec(RECORD_TOOL_REQUEST, ctx.author, payload, event_id)]


def _op_record_tool_result(ctx: _Context, operation: Operation, event_id: str) -> list[_EventSpec]:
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
    return [_EventSpec(RECORD_TOOL_RESULT, ctx.author, payload, event_id)]


def _op_mark_stale(ctx: _Context, operation: Operation, event_id: str) -> list[_EventSpec]:
    entry = ctx.target.entries[operation.parameters["id"]]
    entry.stale = True
    return []


_HANDLERS: dict[str, Callable[[_Context, Operation, str], list[_EventSpec]]] = {
    ADD_ENTRY: _op_add_entry,
    UPDATE_ENTRY: _op_update_entry,
    RETRACT_ENTRY: _op_retract_entry,
    LINK: _op_link,
    RECORD_TOOL_REQUEST: _op_record_tool_request,
    RECORD_TOOL_RESULT: _op_record_tool_result,
    MARK_STALE: _op_mark_stale,
}


class Runtime:
    """Holds the node tree and applies proposals to it."""

    def __init__(
        self,
        root: Node | None = None,
        *,
        clock: Clock = system_clock,
        policy: Policy | None = None,
        derive_stale: bool = True,
    ) -> None:
        self._root = root if root is not None else Node(partition_id="root")
        self._clock = clock
        self._policy = policy if policy is not None else allow_all
        self._derive_stale = derive_stale

    @property
    def root(self) -> Node:
        """The authoritative tree."""
        return self._root

    def apply_proposal(self, proposal: Proposal) -> Node:
        """Apply a proposal atomically and return the updated target node."""
        validate_structure(proposal)
        validate_operation_types(proposal)
        validate_parameters(proposal)
        working = self._root.model_copy(deep=True)
        target = resolve_target(working, proposal.target_partition_id)
        check_base_version(target, proposal)
        version = working.version + 1
        context = _Context(
            target=target,
            root=working,
            version=version,
            author=proposal.author,
            proposal_id=proposal.proposal_id,
            derive_stale=self._derive_stale,
        )
        seen: dict[tuple[int, str], Any] = {}
        for index, operation in enumerate(proposal.operations):
            check_references(target, operation, index)
            check_semantics(target, operation, index, seen)
            _apply_operation(context, operation, index, self._clock)
        decision = self._policy(proposal, working)
        if decision.decision == "deny":
            raise Rejection(
                STAGE_POLICY,
                "policy_denied",
                decision.reason or "denied by policy",
                field="proposal",
                expected="allow",
            )
        for node in _ancestry(working, target):
            node.version = version
            node.version_index[version] = state_hash(node)
        self._root = working
        return target


def _apply_operation(
    context: _Context, operation: Operation, index: int, clock: Clock
) -> None:
    handler = _HANDLERS.get(operation.type)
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
    for spec in handler(context, operation, event_id):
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
        context.target.events.append(event)


def _stale_specs(ctx: _Context, affected_id: int, reason: str) -> list[_EventSpec]:
    """Mark the entries that depend on the affected one as stale."""
    if not ctx.derive_stale:
        return []
    specs: list[_EventSpec] = []
    for entry in list(ctx.target.entries.values()):
        if affected_id in entry.depends_on and not entry.stale:
            entry.stale = True
            payload = {"type": MARK_STALE, "parameters": {"id": entry.id, "reason": reason}}
            specs.append(_EventSpec(MARK_STALE, "system", payload, ctx.reserve_event_id()))
    return specs


def apply_stored_event(node: Node, event: Event) -> None:
    """Apply one stored event to a node. Used by replay; it never emits events."""
    payload = _validated_payload(event)
    handler = _HANDLERS.get(payload["type"])
    if handler is None:
        raise Rejection(
            "replay",
            "malformed_event",
            f"stored event {event.event_id} has an unknown operation type",
            field="operation",
        )
    context = _Context(
        target=node,
        root=node,
        version=event.version_id,
        author=event.author,
        proposal_id=event.proposal_id,
        derive_stale=True,
    )
    operation = Operation(type=payload["type"], parameters=payload["parameters"])
    handler(context, operation, event.event_id)


def _validated_payload(event: Event) -> dict[str, Any]:
    try:
        Event.model_validate(event.model_dump())
    except ValidationError as error:
        raise Rejection(
            "replay", "malformed_event", f"stored event is not valid: {error}", field="event"
        ) from error
    payload = event.operation
    if not isinstance(payload, dict) or "type" not in payload or "parameters" not in payload:
        raise Rejection(
            "replay",
            "malformed_event",
            f"stored event {event.event_id} does not carry a concrete operation",
            field="operation",
        )
    if payload["type"] != event.type:
        raise Rejection(
            "replay",
            "malformed_event",
            f"stored event {event.event_id} disagrees with its operation",
            field="operation",
        )
    return payload


def resolve_target(root: Node, partition_id: str | None) -> Node:
    """The node a proposal targets; the root when no partition is named."""
    if partition_id is None:
        return root
    node = find_partition(root, partition_id)
    if node is None:
        raise Rejection(
            STAGE_REFERENCES,
            "unknown_partition",
            f"no partition named {partition_id}",
            field="target_partition_id",
            expected="an existing partition id",
        )
    return node


def find_partition(root: Node, partition_id: str) -> Node | None:
    """Find a partition anywhere in the tree."""
    if root.partition_id == partition_id:
        return root
    for child in root.substates.values():
        found = find_partition(child, partition_id)
        if found is not None:
            return found
    return None


def attach_child(parent: Node, child: Node) -> None:
    """Attach a child partition as part of the version-0 setup of the parent."""
    parent.substates[child.partition_id] = child
    parent.genesis.setdefault("substates", {})[child.partition_id] = child.genesis
    parent.next_id = max(parent.next_id, max_entry_id(parent) + 1)


def make_entry(
    kind: str,
    fields: dict[str, Any],
    entry_id: int,
    *,
    author: Author = "model",
    created_event: str = "genesis",
) -> Entry:
    """Build an entry for a pre-seeded initial state, with schema-valid fields."""
    return Entry(
        id=entry_id,
        kind=kind,
        fields=validate_fields(kind, fields),
        author=author,
        created_event=created_event,
    )


def check_base_version(target: Node, proposal: Proposal) -> None:
    """Reject a proposal built against a version whose entries have moved on."""
    base = proposal.base_version
    if base is None:
        return
    if base > target.version:
        raise Rejection(
            STAGE_REFERENCES,
            "base_version_ahead",
            f"base_version {base} is ahead of version {target.version}",
            field="base_version",
            expected=f"a version up to {target.version}",
        )
    touched = touched_entry_ids(proposal)
    if not touched:
        return
    for event in target.events:
        if event.version_id <= base:
            continue
        if event_entry_ids(event) & touched:
            raise Rejection(
                STAGE_REFERENCES,
                "base_version_stale",
                f"entries touched by this proposal changed after version {base}",
                field="base_version",
                expected=f"version {base} to still be current",
            )


def touched_entry_ids(proposal: Proposal) -> set[int]:
    """The entries a proposal refers to."""
    touched: set[int] = set()
    for operation in proposal.operations:
        params = operation.parameters
        if operation.type in (UPDATE_ENTRY, RETRACT_ENTRY, LINK):
            touched.add(params["id"])
        elif operation.type == ADD_ENTRY:
            touched.update(params.get("depends_on", []))
            if params["kind"] == "task":
                touched.add(params["fields"]["goal_id"])
    return touched


def event_entry_ids(event: Event) -> set[int]:
    """The entries an event refers to."""
    params = event.operation.get("parameters", {})
    identifiers: set[int] = set()
    for key in ("id", "new_id"):
        value = params.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            identifiers.add(value)
    for key in ("depends_on", "supersedes"):
        value = params.get(key)
        if isinstance(value, list):
            identifiers.update(
                item for item in value if isinstance(item, int) and not isinstance(item, bool)
            )
    return identifiers


def _ancestry(root: Node, target: Node) -> list[Node]:
    """The nodes from the root down to the target, inclusive."""
    if root is target:
        return [root]
    for child in root.substates.values():
        path = _ancestry(child, target)
        if path:
            return [root, *path]
    return []


def _allocate_id(root: Node) -> int:
    """Take the next id from the single counter on the root."""
    entry_id = root.next_id
    root.next_id += 1
    return entry_id


def _as_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None
