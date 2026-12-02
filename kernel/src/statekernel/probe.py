"""A model-free probe harness.

The harness runs scripted proposal sequences against a runtime under a profile and
reports measurements, so that every later policy has a number attached to it. It
makes no model calls. Sizes are measured in characters, not tokens.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .models import Entry, Node, Operation, PolicyDecision, Proposal, Rejection
from .policies import PROFILES
from .render import build_view
from .runtime import Runtime, make_entry

RESULTS_PATH = Path(__file__).resolve().parents[2] / "notes" / "PROBE_RESULTS.md"

PROFILES_TO_RUN = ("default", "lean")

ProposalMaker = Callable[[], Proposal]


class FixedClock:
    """A clock that advances one second per call, so runs are reproducible."""

    def __init__(self) -> None:
        self._now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self._now += timedelta(seconds=1)
        return self._now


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


def _proposal(proposal_id: str, *operations: Operation, target: str | None = None) -> Proposal:
    """A proposal from the host, or from a child writing its own node."""
    return Proposal(
        proposal_id=proposal_id,
        target_partition_id=target,
        source_partition_id=target,
        operations=list(operations),
    )


def _measure(runtime: Runtime, step: int) -> dict[str, int]:
    """The measurements after one step."""
    view = build_view(runtime.root)
    visible = view.active_goals + view.relevant_facts + view.queued_tasks
    measurement = {
        "step": step,
        "rendered_chars": len(runtime.render_prompt()),
        "stale_visible": sum(1 for entry in visible if entry.stale),
        "events": len(runtime.root.events),
        "entries": len(runtime.root.entries),
    }
    for child_id in runtime.root.substates:
        measurement[f"{child_id}_chars"] = len(runtime.render_prompt(child_id))
    return measurement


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


def _result_entry(node: Node) -> Entry:
    """The result entry the parent holds."""
    return next(entry for entry in node.entries.values() if entry.kind == "result")


def _delegate_op(child_id: str) -> Operation:
    """The operation that delegates to a child, with the seeded fact as the seed."""
    return Operation(
        type="delegate",
        parameters={"child_id": child_id, "brief": f"{child_id} work", "seeds": [2]},
    )


def _child_ids(child: Node) -> list[int]:
    """The child's seeded copy of the fact first, then the entries it wrote itself."""
    seed = next(entry for entry in child.entries.values() if entry.seeded_from is not None)
    own = [entry.id for entry in child.entries.values() if entry.seeded_from is None]
    return [seed.id, *own]


def _deliver(runtime: Runtime, child_id: str, proposal_id: str) -> Proposal:
    """The child delivers the entries it worked on, which the parent will flag."""
    items = _child_ids(runtime.root.substates[child_id])
    return _proposal(
        proposal_id,
        Operation(
            type="submit_result",
            parameters={"summary": "done", "items": items, "status": "completed"},
        ),
        target=child_id,
    )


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
    base = _entries_of_type(runtime.root, "shared")[0]
    dependents = _entries_of_type(runtime.root, "dependent")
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


def _delegation(profile: str) -> dict[str, Any]:
    """A parent delegates to two children: one delivers a result, one is closed."""
    runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile])
    makers: list[ProposalMaker] = [
        lambda: _proposal("delegate_alpha", _delegate_op("alpha")),
        lambda: _proposal("delegate_beta", _delegate_op("beta")),
        lambda: _proposal("moved_on", _update(2, "moved on")),
        lambda: _deliver(runtime, "alpha", "alpha_delivers"),
        lambda: _close_proposal(runtime, "beta"),
    ]
    return _summary("delegation", profile, runtime, _run(runtime, makers))


def _close_proposal(runtime: Runtime, child_id: str) -> Proposal:
    """The parent closes the delegation to a child that ran out of time."""
    delegation = next(
        e for e in runtime.root.entries.values()
        if e.kind == "delegation" and e.fields["child_id"] == child_id
    )
    params = {"id": delegation.id, "status": "timed_out"}
    return _proposal("close_beta", Operation(type="close_delegation", parameters=params))


def _adoption(profile: str) -> dict[str, Any]:
    """Adopting a child's items against re-adding them by hand."""
    ways: dict[str, Any] = {}
    steps: list[dict[str, int]] = []
    runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile])
    for name, adopt in (("adopt", True), ("retype", False)):
        runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile])
        steps = _run(runtime, _adoption_makers(runtime, adopt))
        result = _result_entry(runtime.root)
        taken = [e for e in runtime.root.entries.values() if result.id in e.depends_on]
        ways[name] = {
            "entries_created": len(runtime.root.entries) - len(base_state().entries),
            "events": len(runtime.root.events),
            "provenance": bool(taken),
            "rendered_chars": steps[-1]["rendered_chars"] if steps else 0,
        }
    summary = _summary("adoption", profile, runtime, steps)
    summary["ways"] = ways
    return summary


def _adoption_makers(runtime: Runtime, adopt: bool) -> list[ProposalMaker]:
    """The proposals of the adoption scenario, one way or the other."""
    makers: list[ProposalMaker] = [
        lambda: _proposal("delegate", _delegate_op("worker")),
        lambda: _proposal(
            "work", _fact("finding", "one"), _fact("finding", "two"), target="worker"
        ),
        lambda: _proposal("moved_on", _update(2, "moved on")),
        lambda: _deliver(runtime, "worker", "deliver"),
    ]
    makers.extend(_item_maker(runtime, index, adopt) for index in range(3))
    return makers


def _item_maker(runtime: Runtime, index: int, adopt: bool) -> ProposalMaker:
    """The proposal that takes one item of the result into the parent."""
    return lambda: _take_item(runtime, index, adopt)


def _take_item(runtime: Runtime, index: int, adopt: bool) -> Proposal:
    """Take one item of the result into the parent, by adoption or by hand."""
    result = _result_entry(runtime.root)
    item = result.fields["items"][index]
    if adopt:
        return _proposal(
            f"adopt_{index}",
            Operation(
                type="adopt_item",
                parameters={"result_id": result.id, "item": index, "accept_conflict": True},
            ),
        )
    return _proposal(
        f"retype_{index}",
        Operation(type="add_entry", parameters={"kind": item["kind"], "fields": item["fields"]}),
    )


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
        "rejection_chars": 0,
        "rejections": 0,
        "events": len(runtime.root.events),
        "entries_created": len(runtime.root.entries) - len(base_state().entries),
    }


SCENARIOS: dict[str, Callable[[str], dict[str, Any]]] = {
    "stale_review_rewrite": lambda profile: _stale_review(profile, "rewrite"),
    "stale_review_confirm": lambda profile: _stale_review(profile, "confirm"),
    "bad_proposals": _bad_proposals,
    "growth": _growth,
    "delegation": _delegation,
    "adoption": _adoption,
}


def run_scenario(scenario: str, profile: str) -> dict[str, Any]:
    """The measurements of one scenario under one profile."""
    return SCENARIOS[scenario](profile)


def run_all(profiles: tuple[str, ...] = PROFILES_TO_RUN) -> dict[str, Any]:
    """Every scenario under every profile, as plain data."""
    results: dict[str, Any] = {}
    for profile in profiles:
        results[profile] = {name: run_scenario(name, profile) for name in SCENARIOS}
    return results


def table(results: dict[str, Any]) -> str:
    """A compact table of the measurements."""
    header = ("scenario", "profile", "steps", "chars", "rejection_chars", "events", "entries")
    rows: list[tuple[str, ...]] = [header]
    for profile, scenarios in results.items():
        for scenario, measurement in scenarios.items():
            steps = measurement["steps"]
            values = (
                scenario,
                profile,
                len(steps),
                steps[-1]["rendered_chars"] if steps else 0,
                measurement["rejection_chars"],
                measurement["events"],
                measurement["entries_created"],
            )
            rows.append(tuple(str(value) for value in values))
    widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(widths[column]) for column, cell in enumerate(row)) for row in rows
    )


def write_results(results: dict[str, Any], path: Path | None = None) -> None:
    """Write the measurements to the notes, where they are git-ignored."""
    target = path if path is not None else RESULTS_PATH
    if not target.parent.exists():
        return
    body = "\n".join(
        [
            "# Probe results",
            "",
            "Sizes are characters, not tokens. Generated by `python -m statekernel.probe`.",
            "",
            "```",
            table(results),
            "```",
            "",
        ]
    )
    target.write_text(body, encoding="utf-8")


def main() -> None:
    """Run every scenario, print the table and write the results."""
    results = run_all()
    print(table(results))
    write_results(results)


if __name__ == "__main__":
    main()
