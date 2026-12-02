"""A model-free probe harness.

The harness runs scripted proposal sequences against a runtime under a profile and
reports measurements, so that every later policy has a number attached to it. It
makes no model calls and no network calls.

Sizes are measured in characters, not tokens: characters are a proxy for how much
text a model reads, and they are only comparable between renderings of the same
state.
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


class FixedClock:
    """A clock that advances one second per call, so runs are reproducible."""

    def __init__(self) -> None:
        self._now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self._now += timedelta(seconds=1)
        return self._now


def base_state() -> Node:
    """A goal and a fact to build the scenarios on."""
    return Node(
        partition_id="root",
        entries={
            1: make_entry("goal", {"description": "Ship the kernel", "priority": "high"}, 1),
            2: make_entry("fact", {"type": "base", "value": "a value", "source": "system"}, 2),
        },
    )


def _fact(
    kind: str,
    value: str,
    source: str = "system",
    ref: str | None = None,
    depends_on: list[Any] | None = None,
    **extra: Any,
) -> Operation:
    """An operation that adds a fact, optionally with an alias or dependencies."""
    params: dict[str, Any] = {
        "kind": "fact",
        "fields": {"type": kind, "value": value, "source": source},
    }
    if ref is not None:
        params["ref"] = ref
    if depends_on is not None:
        params["depends_on"] = depends_on
    params.update(extra)
    return Operation(type="add_entry", parameters=params)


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
    return {
        "step": step,
        "rendered_chars": len(runtime.render_prompt()),
        "stale_visible": sum(1 for entry in visible if entry.stale),
        "events": len(runtime.root.events),
        "entries": len(runtime.root.entries),
    }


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
    base = _entry_of_type(runtime.root, "shared")
    dependents = _entries_of_type(runtime.root, "dependent")
    runtime.apply_proposal(
        _proposal(
            "s2",
            Operation(
                type="update_entry", parameters={"id": base.id, "fields": {"value": "changed"}}
            ),
        )
    )
    steps.append(_measure(runtime, len(steps) + 1))
    for index, dependent in enumerate(dependents, start=1):
        runtime.apply_proposal(_proposal(f"s3_{index}", _resolution(way, dependent.id)))
        steps.append(_measure(runtime, len(steps) + 1))
    return _summary(f"stale_review_{way}", profile, runtime, steps)


def _resolution(way: str, entry_id: int) -> Operation:
    """The operation that resolves a stale entry, one way or the other."""
    if way == "rewrite":
        return Operation(
            type="update_entry", parameters={"id": entry_id, "fields": {"value": "reviewed"}}
        )
    return Operation(type="confirm_entry", parameters={"id": entry_id})


BAD_PROPOSAL_SPECS: tuple[tuple[str, tuple[Operation, ...]], ...] = (
    ("", (_fact("t", "v", source="user"),)),
    ("b2", (Operation(type="not_an_operation", parameters={}),)),
    ("b3", (_fact("t", "v", source="user", surprise=1),)),
    ("b4", (_fact("t", "v", source="user", id=99),)),
    ("b5", (Operation(type="update_entry", parameters={"id": 404, "fields": {"value": "v"}}),)),
    (
        "b6",
        (
            Operation(
                type="update_entry", parameters={"id": {"ref": "nope"}, "fields": {"value": "v"}}
            ),
        ),
    ),
    (
        "b7",
        (
            Operation(type="update_goal", parameters={"id": 1, "fields": {"status": "completed"}}),
            Operation(type="update_goal", parameters={"id": 1, "fields": {"status": "abandoned"}}),
        ),
    ),
    ("b8", (_fact("t", "v", source="user"),)),
)


def bad_proposals() -> tuple[Proposal, ...]:
    """Eight proposals that each fail at a different stage of the pipeline."""
    return tuple(
        Proposal(proposal_id=proposal_id, operations=list(operations))
        for proposal_id, operations in BAD_PROPOSAL_SPECS
    )


def _delegate(runtime: Runtime, child_id: str) -> None:
    """Delegate to a child, with the seeded fact as the seed."""
    runtime.apply_proposal(
        _proposal(
            f"delegate_{child_id}",
            Operation(
                type="delegate",
                parameters={
                    "child_id": child_id,
                    "brief": f"{child_id} work",
                    "seeds": [2],
                },
            ),
        )
    )


def _delegation(profile: str) -> dict[str, Any]:
    """A parent delegates to two children: one delivers a result, one is closed."""
    runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile])
    steps: list[dict[str, int]] = []

    def measure() -> None:
        measurement = _measure(runtime, len(steps) + 1)
        for child_id in ("alpha", "beta"):
            if child_id in runtime.root.substates:
                measurement[f"{child_id}_chars"] = len(runtime.render_prompt(child_id))
        steps.append(measurement)

    _delegate(runtime, "alpha")
    measure()
    _delegate(runtime, "beta")
    measure()
    runtime.apply_proposal(
        _proposal(
            "moved_on",
            Operation(
                type="update_entry", parameters={"id": 2, "fields": {"value": "moved on"}}
            ),
        )
    )
    measure()
    _deliver_result(runtime, "alpha")
    measure()
    _close_delegation(runtime, "beta")
    measure()
    return _summary("delegation", profile, runtime, steps)


def _deliver_result(runtime: Runtime, child_id: str) -> None:
    """The child delivers the seed it worked on, which the parent will flag."""
    child = runtime.root.substates[child_id]
    seed = next(entry for entry in child.entries.values() if entry.seeded_from is not None)
    runtime.apply_proposal(
        _proposal(
            "alpha_delivers",
            Operation(
                type="submit_result",
                parameters={
                    "summary": "alpha is done",
                    "items": [seed.id],
                    "status": "completed",
                },
            ),
            target=child_id,
        )
    )


def _close_delegation(runtime: Runtime, child_id: str) -> None:
    """The parent closes the delegation to a child that ran out of time."""
    delegation = next(
        entry
        for entry in runtime.root.entries.values()
        if entry.kind == "delegation" and entry.fields["child_id"] == child_id
    )
    runtime.apply_proposal(
        _proposal(
            "close_beta",
            Operation(
                type="close_delegation",
                parameters={"id": delegation.id, "status": "timed_out"},
            ),
        )
    )


def _bad_proposals(profile: str) -> dict[str, Any]:
    """Run the eight bad proposals and measure the text they cost."""
    runtime = Runtime(
        base_state(), clock=FixedClock(), profile=PROFILES[profile], policy=_deny
    )
    steps: list[dict[str, int]] = []
    rejection_chars = 0
    rejections = 0
    for proposal in bad_proposals():
        try:
            runtime.apply_proposal(proposal)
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
    steps: list[dict[str, int]] = []
    for index in range(50):
        runtime.apply_proposal(
            _proposal(
                f"g{index}",
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": f"t{index}", "value": f"v{index}", "source": "model"},
                    },
                ),
            )
        )
        steps.append(_measure(runtime, len(steps) + 1))
    return _summary("growth", profile, runtime, steps)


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


def _entry_of_type(node: Node, entry_type: str) -> Entry:
    """The first entry with the given field value."""
    return next(entry for entry in node.entries.values() if entry.fields.get("type") == entry_type)


def _entries_of_type(node: Node, entry_type: str) -> list[Entry]:
    """The entries with the given field value, in id order."""
    return [e for _, e in sorted(node.entries.items()) if e.fields.get("type") == entry_type]


SCENARIOS: dict[str, Callable[[str], dict[str, Any]]] = {
    "stale_review_rewrite": lambda profile: _stale_review(profile, "rewrite"),
    "stale_review_confirm": lambda profile: _stale_review(profile, "confirm"),
    "bad_proposals": _bad_proposals,
    "growth": _growth,
    "delegation": _delegation,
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
    rows = [header]
    for profile, scenarios in results.items():
        for scenario, measurement in scenarios.items():
            steps = measurement["steps"]
            rows.append(
                (
                    scenario,
                    profile,
                    str(len(steps)),
                    str(steps[-1]["rendered_chars"] if steps else 0),
                    str(measurement["rejection_chars"]),
                    str(measurement["events"]),
                    str(measurement["entries_created"]),
                )
            )
    widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(widths[column]) for column, cell in enumerate(row)) for row in rows
    )


def write_results(results: dict[str, Any], path: Path | None = None) -> None:
    """Write the measurements to the notes, where they are git-ignored."""
    target = path if path is not None else RESULTS_PATH
    if not target.parent.exists():
        return
    lines = [
        "# Probe results",
        "",
        "Sizes are characters, not tokens. Generated by `python -m statekernel.probe`.",
        "",
        "```",
        table(results),
        "```",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run every scenario, print the table and write the results."""
    results = run_all()
    print(table(results))
    write_results(results)


if __name__ == "__main__":
    main()
