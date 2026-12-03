"""Applying proposals: id allocation, the single pass, and an atomic commit.

A proposal is applied to a deep copy of the node. The copy becomes authoritative
only when every operation has been applied and the host policy has allowed it, so a
rejected proposal leaves the live state and the event log untouched.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from .kinds import validate_fields
from .models import (
    STAGE_POLICY,
    Author,
    Context,
    Entry,
    EventSpec,
    Node,
    Operation,
    PolicyDecision,
    Proposal,
    Rejection,
    max_entry_id,
    state_hash,
)
from .ops import apply_operation
from .policies import DEFAULT_PROFILE, Profile
from .references import check_base_version, check_references
from .refs import resolve_operation
from .validation import (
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
    """Holds the node and applies proposals to it."""

    def __init__(
        self,
        node: Node | None = None,
        *,
        clock: Clock = system_clock,
        policy: Policy | None = None,
        profile: Profile | None = None,
    ) -> None:
        self._node = node if node is not None else Node(partition_id="root")
        self._clock = clock
        self._policy = policy if policy is not None else allow_all
        self._profile = profile if profile is not None else DEFAULT_PROFILE

    @classmethod
    def from_node(
        cls,
        node: Node,
        *,
        clock: Clock = system_clock,
        policy: Policy | None = None,
        profile: Profile | None = None,
    ) -> Runtime:
        """A runtime that holds the given node, with its ids and versions."""
        return cls(node, clock=clock, policy=policy, profile=profile)

    @property
    def node(self) -> Node:
        """The node as it stands, as a copy: the caller cannot change the state."""
        return self._node.model_copy(deep=True)

    @property
    def profile(self) -> Profile:
        """The policy choices this runtime uses."""
        return self._profile

    def render_prompt(self) -> str:
        """The text a model reads, under this runtime's profile."""
        return self._profile.render(self._node)

    def apply_proposal(self, proposal: Proposal) -> Node:
        """Apply a proposal atomically and return a copy of the updated node.

        The caller never holds the live node, so it cannot change the state behind
        the runtime's back.
        """
        try:
            self._apply_proposal(proposal)
        except Rejection as rejection:
            rejection.feedback = self._profile.feedback(rejection)
            raise
        return self._node.model_copy(deep=True)

    def _apply_proposal(self, proposal: Proposal) -> None:
        """Validate, apply and commit a proposal."""
        validate_structure(proposal)
        validate_operation_types(proposal)
        working = self._node.model_copy(deep=True)
        validate_parameters(proposal, working)
        check_base_version(working, proposal)
        self._apply(proposal, working)
        self._node = working

    def _apply(self, proposal: Proposal, working: Node) -> None:
        """Apply every operation of a proposal to the working copy of the node."""
        version = working.version + 1
        context = Context(
            target=working,
            version=version,
            author=proposal.author,
            proposal_id=proposal.proposal_id,
        )
        aliases: dict[str, int] = {}
        seen: dict[tuple[int, str], Any] = {}
        for index, operation in enumerate(proposal.operations):
            try:
                resolved = resolve_operation(operation, working, aliases, index)
                check_references(working, resolved, index)
                check_semantics(working, resolved, index, seen)
                specs = apply_operation(context, resolved, index, self._clock)
            except Rejection as rejection:
                raise rejection.with_op_index(index) from None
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
        working.version = version
        working.version_index[version] = state_hash(working)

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

def _refresh_counters(node: Node) -> None:
    """The node's id counter sits above the ids it holds."""
    node.next_id = max(node.next_id, max_entry_id(node) + 1)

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
