"""Applying proposals: id allocation, the single pass, and an atomic commit.

A proposal is applied to a deep copy of the tree. The copy becomes authoritative
only when every operation has been applied and the host policy has allowed it, so a
rejected proposal leaves the live state and the event log untouched.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from .hierarchy import delegation_entry, find_parent
from .kinds import TASK, validate_fields
from .models import (
    ADD_ENTRY,
    DELEGATE,
    LINK,
    RETRACT_ENTRY,
    STAGE_POLICY,
    STAGE_REFERENCES,
    UPDATE_ENTRY,
    Author,
    Context,
    Entry,
    Event,
    EventSpec,
    Node,
    Operation,
    PolicyDecision,
    Proposal,
    Rejection,
    find_partition,
    max_entry_id,
    resolve_target,
    state_hash,
)
from .ops import apply_operation
from .policies import DEFAULT_PROFILE, PROFILES, Profile
from .refs import resolve_operation
from .validation import (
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
    return datetime.now(UTC)


def allow_all(_proposal: Proposal, _node: Node) -> PolicyDecision:
    """The default policy: allow everything."""
    return PolicyDecision(decision="allow")


class Runtime:
    """Holds the node tree and applies proposals to it."""

    def __init__(
        self,
        root: Node | None = None,
        *,
        clock: Clock = system_clock,
        policy: Policy | None = None,
        profile: Profile | None = None,
        profiles: dict[str, Profile] | None = None,
        derive_stale: bool = True,
    ) -> None:
        self._root = root if root is not None else Node(partition_id="root")
        self._clock = clock
        self._policy = policy if policy is not None else allow_all
        self._profiles = profiles if profiles is not None else dict(PROFILES)
        self._profile = profile if profile is not None else self._profiles.get(
            DEFAULT_PROFILE.name, DEFAULT_PROFILE
        )
        self._derive_stale = derive_stale

    @property
    def root(self) -> Node:
        """The authoritative tree."""
        return self._root

    @property
    def profile(self) -> Profile:
        """The policy choices this runtime falls back on."""
        return self._profile

    @property
    def profiles(self) -> dict[str, Profile]:
        """The profiles a node may name."""
        return self._profiles

    def render_prompt(self, partition_id: str | None = None) -> str:
        """A node rendered under its own profile, else the nearest ancestor's, else ours."""
        node = resolve_target(self._root, partition_id)
        target = node if node is not None else self._root
        return self._profile_for(target).render(target, self._delegation_for(target))

    def _delegation_for(self, node: Node) -> Entry | None:
        """The delegation a node works under, if it has one."""
        parent = find_parent(self._root, node.partition_id)
        if parent is None:
            return None
        return delegation_entry(parent, node.partition_id)

    def _profile_for(self, node: Node | None) -> Profile:
        """The profile a node works under."""
        current = node
        while current is not None:
            if current.profile is not None:
                profile = self._profiles.get(current.profile)
                if profile is not None:
                    return profile
            current = find_parent(self._root, current.partition_id)
        return self._profile

    def apply_proposal(self, proposal: Proposal) -> Node:
        """Apply a proposal atomically and return the updated target node."""
        try:
            return self._apply_proposal(proposal)
        except Rejection as rejection:
            target = resolve_target(self._root, proposal.target_partition_id)
            rejection.feedback = self._profile_for(target).feedback(rejection)
            raise

    def _apply_proposal(self, proposal: Proposal) -> Node:
        """Validate, apply and commit a proposal."""
        validate_structure(proposal)
        validate_operation_types(proposal)
        working = self._root.model_copy(deep=True)
        target = resolve_target(working, proposal.target_partition_id)
        validate_parameters(proposal, target)
        if target is None:
            raise Rejection(
                STAGE_REFERENCES,
                "unknown_partition",
                f"no partition named {proposal.target_partition_id}",
                field="target_partition_id",
                expected="an existing partition id",
            )
        check_scope(working, target, proposal)
        check_profile(working, proposal, self._profiles)
        check_base_version(target, proposal)
        self._apply(proposal, working, target)
        self._root = working
        return target

    def _apply(self, proposal: Proposal, working: Node, target: Node) -> None:
        """Apply every operation of a proposal to the working copy of the tree."""
        version = working.version + 1
        context = Context(
            target=target,
            root=working,
            version=version,
            author=proposal.author,
            proposal_id=proposal.proposal_id,
            derive_stale=self._derive_stale,
        )
        aliases: dict[str, int] = {}
        seen: dict[tuple[int, str], Any] = {}
        for index, operation in enumerate(proposal.operations):
            resolved = resolve_operation(operation, target, aliases)
            check_references(target, resolved, index)
            check_semantics(working, target, resolved, index, seen)
            specs = apply_operation(context, resolved, index, self._clock)
            _remember_alias(operation, specs, aliases)
        decision = self._policy(proposal, working)
        if decision.decision == "deny":
            raise Rejection(
                STAGE_POLICY,
                "policy_denied",
                decision.reason or "denied by policy",
                field="proposal",
                expected="allow",
            )
        self._run_validators(proposal, working)
        _refresh_counters(working)
        for node in _ancestry(working, target):
            node.version = version
            node.version_index[version] = state_hash(node)

    def _run_validators(self, proposal: Proposal, node: Node) -> None:
        """Run the profile's validators over the result; they refuse in the policy stage."""
        for validator in self._profile.validators:
            rejection = validator(node, proposal)
            if rejection is None:
                continue
            raise Rejection(
                STAGE_POLICY,
                rejection.rule,
                rejection.message,
                op_index=rejection.op_index,
                field=rejection.field,
                expected=rejection.expected,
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
    """The concrete entries a proposal refers to; an alias names an entry of this proposal."""
    touched: set[int] = set()
    for operation in proposal.operations:
        params = operation.parameters
        if operation.type in (UPDATE_ENTRY, RETRACT_ENTRY, LINK):
            touched.update(_as_ids([params.get("id")]))
        elif operation.type == ADD_ENTRY:
            touched.update(_as_ids(params.get("depends_on", [])))
            if params["kind"] == TASK:
                touched.update(_as_ids([params["fields"].get("goal_id")]))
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


def _as_ids(values: list[Any]) -> set[int]:
    """The integer ids among the values."""
    return {value for value in values if isinstance(value, int) and not isinstance(value, bool)}


def check_scope(root: Node, target: Node, proposal: Proposal) -> None:
    """A node writes only its own node, and a child only while it is delegated."""
    source = proposal.source_partition_id
    if source is not None:
        if find_partition(root, source) is None:
            raise Rejection(
                STAGE_REFERENCES,
                "unknown_partition",
                f"no partition named {source}",
                field="source_partition_id",
                expected="an existing partition id",
            )
        if source != target.partition_id:
            raise Rejection(
                STAGE_REFERENCES,
                "scope_violation",
                f"a proposal from {source} may not write {target.partition_id}",
                field="source_partition_id",
                expected=target.partition_id,
            )
    parent = find_parent(root, target.partition_id)
    if parent is None:
        return
    delegation = delegation_entry(parent, target.partition_id)
    status = delegation.fields.get("status") if delegation is not None else None
    brief = delegation.fields.get("brief") if delegation is not None else None
    if status != "pending":
        detail = f"delegation closed ({status or 'not open'})"
        if brief:
            detail = f"{detail}: {brief}"
        raise Rejection(
            STAGE_REFERENCES,
            "child_closed",
            detail,
            field="target_partition_id",
            expected=detail,
        )


def check_profile(root: Node, proposal: Proposal, profiles: dict[str, Profile]) -> None:
    """A delegation may only name a profile the runtime knows."""
    for index, operation in enumerate(proposal.operations):
        if operation.type != DELEGATE:
            continue
        name = operation.parameters.get("profile")
        if name is None or name in profiles:
            continue
        raise Rejection(
            STAGE_REFERENCES,
            "unknown_profile",
            f"no profile named {name}",
            op_index=index,
            field="profile",
            expected="a known profile name",
        )


def _refresh_counters(node: Node) -> None:
    """Every node's id counter sits above the ids in its own subtree."""
    node.next_id = max(node.next_id, max_entry_id(node) + 1)
    for child in node.substates.values():
        _refresh_counters(child)


def _remember_alias(
    operation: Operation, specs: list[EventSpec], aliases: dict[str, int]
) -> None:
    """Record the id of the entry an operation named with an alias."""
    alias = operation.parameters.get("ref")
    if not isinstance(alias, str):
        return
    for spec in specs:
        entry_id = spec.operation.get("parameters", {}).get("id")
        if isinstance(entry_id, int) and not isinstance(entry_id, bool):
            aliases[alias] = entry_id
            return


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


def _ancestry(root: Node, target: Node) -> list[Node]:
    """The nodes from the root down to the target, inclusive."""
    if root is target:
        return [root]
    for child in root.substates.values():
        path = _ancestry(child, target)
        if path:
            return [root, *path]
    return []
