"""The scenarios the probe measures: what each one proposes and what it reports."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from .models import Entry, Node, Operation, PolicyDecision, Proposal, Rejection
from .policies import PROFILES
from .render import build_view
from .retry import propose_with_retries
from .runtime import Runtime, make_entry


class FixedClock:
    """A clock that advances one second per call, so runs are reproducible."""

    def __init__(self) -> None:
        self._now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self._now += timedelta(seconds=1)
        return self._now


ProposalMaker = Callable[[], Proposal]

def base_state() -> Node:
    """A goal and a fact to build the scenarios on."""
    goal = make_entry("goal", {"description": "Ship the kernel", "priority": "high"}, 1)
    fact = make_entry("fact", {"type": "base", "value": "a value", "source": "system"}, 2)
    return Node(partition_id="root", entries={1: goal, 2: fact})

def _fact(kind: str, value: str, source: str = "system", **extra: Any) -> Operation:
    """An operation that adds a fact, optionally with an alias or dependencies."""
    params: dict[str, Any] = {
        "kind": "fact",
        "fields": {"type": kind, "value": value, "source": source},
    }
    params.update(extra)
    return Operation(type="add_entry", parameters=params)

def _update(entry_id: Any, value: str) -> Operation:
    """An operation that changes the value of an entry."""
    return Operation(type="update_entry", parameters={"id": entry_id, "fields": {"value": value}})

def _proposal(proposal_id: str, *operations: Operation) -> Proposal:
    """A proposal from the host."""
    return Proposal(proposal_id=proposal_id, operations=list(operations))

def _measure(runtime: Runtime, step: int) -> dict[str, int]:
    """The measurements after one step."""
    view = build_view(runtime.node)
    visible = view.active_goals + view.relevant_facts + view.queued_tasks
    return {
        "step": step,
        "rendered_chars": len(runtime.render_prompt()),
        "stale_visible": sum(1 for entry in visible if entry.stale),
        "events": len(runtime.node.events),
        "entries": len(runtime.node.entries),
    }

def _run(runtime: Runtime, makers: list[ProposalMaker]) -> list[dict[str, int]]:
    """Apply the proposals one by one, measuring after each."""
    steps: list[dict[str, int]] = []
    for make in makers:
        runtime.apply_proposal(make())
        steps.append(_measure(runtime, len(steps) + 1))
    return steps

def _entries_of_type(node: Node, entry_type: str) -> list[Entry]:
    """The entries with the given field value, in id order."""
    return [e for _, e in sorted(node.entries.items()) if e.fields.get("type") == entry_type]

SHARED_FACT_PROPOSAL = _proposal(
    "s1",
    _fact("shared", "a value", ref="shared"),
    _fact("dependent", "one", depends_on=[{"ref": "shared"}]),
    _fact("dependent", "two", depends_on=[{"ref": "shared"}]),
    _fact("dependent", "three", depends_on=[{"ref": "shared"}]),
)

def _stale_review(profile: str, way: str) -> dict[str, Any]:
    """Make a fact stale for three dependents, then resolve it one way or the other."""
    runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile])
    steps: list[dict[str, int]] = []
    runtime.apply_proposal(SHARED_FACT_PROPOSAL)
    steps.append(_measure(runtime, len(steps) + 1))
    base = _entries_of_type(runtime.node, "shared")[0]
    dependents = _entries_of_type(runtime.node, "dependent")
    runtime.apply_proposal(_proposal("s2", _update(base.id, "changed")))
    steps.append(_measure(runtime, len(steps) + 1))
    for index, dependent in enumerate(dependents, start=1):
        runtime.apply_proposal(_proposal(f"s3_{index}", _resolution(way, dependent.id)))
        steps.append(_measure(runtime, len(steps) + 1))
    return _summary(f"stale_review_{way}", profile, runtime, steps)

def _resolution(way: str, entry_id: int) -> Operation:
    """The operation that resolves a stale entry, one way or the other."""
    if way == "rewrite":
        return _update(entry_id, "reviewed")
    return Operation(type="confirm_entry", parameters={"id": entry_id})

BAD_PROPOSAL_SPECS: tuple[tuple[str, tuple[Operation, ...]], ...] = (
    ("", (_fact("t", "v", source="user"),)),
    ("b2", (Operation(type="not_an_operation", parameters={}),)),
    ("b3", (_fact("t", "v", source="user", surprise=1),)),
    ("b4", (_fact("t", "v", source="user", id=99),)),
    ("b5", (_update(404, "v"),)),
    ("b6", (_update({"ref": "nope"}, "v"),)),
    (
        "b7",
        (
            Operation(type="update_goal", parameters={"id": 1, "fields": {"status": "completed"}}),
            Operation(type="update_goal", parameters={"id": 1, "fields": {"status": "abandoned"}}),
        ),
    ),
    ("b8", (_fact("t", "v", source="user"),)),
)

def _bad_proposals(profile: str) -> dict[str, Any]:
    """Run the eight bad proposals and measure the text they cost."""
    runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile], policy=_deny)
    steps: list[dict[str, int]] = []
    rejection_chars = 0
    rejections = 0
    for proposal_id, operations in BAD_PROPOSAL_SPECS:
        try:
            runtime.apply_proposal(Proposal(proposal_id=proposal_id, operations=list(operations)))
        except Rejection as rejection:
            rejections += 1
            rejection_chars += len(rejection.feedback or rejection.message)
        steps.append(_measure(runtime, len(steps) + 1))
    summary = _summary("bad_proposals", profile, runtime, steps)
    summary["rejection_chars"] = rejection_chars
    summary["rejections"] = rejections
    return summary

def _deny(_proposal: Proposal, _node: Node) -> PolicyDecision:
    """A host policy that refuses everything that reaches the policy stage."""
    return PolicyDecision(decision="deny", reason="not allowed here")

def _growth(profile: str) -> dict[str, Any]:
    """Add fifty entries, one proposal at a time."""
    runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile])
    makers: list[ProposalMaker] = [_growth_step(index) for index in range(50)]
    return _summary("growth", profile, runtime, _run(runtime, makers))

def _growth_step(index: int) -> ProposalMaker:
    """The proposal that adds one more entry."""
    return lambda: _proposal(
        f"g{index}",
        Operation(
            type="add_entry",
            parameters={
                "kind": "fact",
                "fields": {"type": f"t{index}", "value": f"v{index}", "source": "model"},
            },
        ),
    )

def _summary(
    scenario: str, profile: str, runtime: Runtime, steps: list[dict[str, int]]
) -> dict[str, Any]:
    """The measurements of one run."""
    return {
        "scenario": scenario,
        "profile": profile,
        "steps": steps,
        "attempts": len(steps),
        "rejection_chars": 0,
        "rejections": 0,
        "events": len(runtime.node.events),
        "entries_created": len(runtime.node.entries) - len(base_state().entries),
    }

def _retry_loop(profile: str) -> dict[str, Any]:
    """A proposer that is refused once, reads the feedback, and fixes the proposal."""
    runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile])
    steps: list[dict[str, int]] = []
    feedbacks: list[str] = []

    def propose(rejection: Rejection | None) -> Proposal:
        steps.append(_measure(runtime, len(steps) + 1))
        if rejection is None:
            return _proposal("r1", _update(404, "v"))
        feedbacks.append(rejection.feedback or rejection.message)
        return _proposal("r2", _fact("fixed", "a value", source="user"))

    propose_with_retries(runtime, propose)
    steps.append(_measure(runtime, len(steps) + 1))
    summary = _summary("retry_loop", profile, runtime, steps)
    summary["attempts"] = len(steps) - 1
    summary["rejection_chars"] = len(feedbacks[0]) if feedbacks else 0
    summary["rejections"] = len(feedbacks)
    return summary

SCENARIOS: dict[str, Callable[[str], dict[str, Any]]] = {
    "stale_review_rewrite": lambda profile: _stale_review(profile, "rewrite"),
    "stale_review_confirm": lambda profile: _stale_review(profile, "confirm"),
    "bad_proposals": _bad_proposals,
    "growth": _growth,
    "retry_loop": _retry_loop,
}
