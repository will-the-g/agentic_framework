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


def _stale_review(profile: str, way: str) -> dict[str, Any]:
    """Make a fact stale for three dependents, then resolve it one way or the other."""
    runtime = Runtime(base_state(), clock=FixedClock(), profile=PROFILES[profile])
    steps: list[dict[str, int]] = []
    runtime.apply_proposal(
        Proposal(
            proposal_id="s1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "shared", "value": "a value", "source": "system"},
                        "ref": "shared",
                    },
                ),
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "dependent", "value": "one", "source": "system"},
                        "depends_on": [{"ref": "shared"}],
                    },
                ),
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "dependent", "value": "two", "source": "system"},
                        "depends_on": [{"ref": "shared"}],
                    },
                ),
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "dependent", "value": "three", "source": "system"},
                        "depends_on": [{"ref": "shared"}],
                    },
                ),
            ],
        )
    )
    steps.append(_measure(runtime, len(steps) + 1))
    base = _entry_of_type(runtime.root, "shared")
    dependents = _entries_of_type(runtime.root, "dependent")
    runtime.apply_proposal(
        Proposal(
            proposal_id="s2",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": base.id, "fields": {"value": "changed"}}
                )
            ],
        )
    )
    steps.append(_measure(runtime, len(steps) + 1))
    for index, dependent in enumerate(dependents, start=1):
        operation = _resolution(way, dependent.id)
        runtime.apply_proposal(
            Proposal(proposal_id=f"s3_{index}", operations=[operation])
        )
        steps.append(_measure(runtime, len(steps) + 1))
    return _summary(f"stale_review_{way}", profile, runtime, steps)


def _resolution(way: str, entry_id: int) -> Operation:
    """The operation that resolves a stale entry, one way or the other."""
    if way == "rewrite":
        return Operation(
            type="update_entry", parameters={"id": entry_id, "fields": {"value": "reviewed"}}
        )
    return Operation(type="confirm_entry", parameters={"id": entry_id})


def bad_proposals() -> tuple[Proposal, ...]:
    """Eight proposals that each fail at a different stage of the pipeline."""
    return (
        Proposal(
            proposal_id="",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "t", "value": "v", "source": "user"},
                    },
                )
            ],
        ),
        Proposal(
            proposal_id="b2",
            operations=[Operation(type="not_an_operation", parameters={})],
        ),
        Proposal(
            proposal_id="b3",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "t", "value": "v", "source": "user"},
                        "surprise": 1,
                    },
                )
            ],
        ),
        Proposal(
            proposal_id="b4",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "t", "value": "v", "source": "user"},
                        "id": 99,
                    },
                )
            ],
        ),
        Proposal(
            proposal_id="b5",
            operations=[
                Operation(type="update_entry", parameters={"id": 404, "fields": {"value": "v"}})
            ],
        ),
        Proposal(
            proposal_id="b6",
            operations=[
                Operation(
                    type="update_entry",
                    parameters={"id": {"ref": "nope"}, "fields": {"value": "v"}},
                )
            ],
        ),
        Proposal(
            proposal_id="b7",
            operations=[
                Operation(
                    type="update_goal", parameters={"id": 1, "fields": {"status": "completed"}}
                ),
                Operation(
                    type="update_goal", parameters={"id": 1, "fields": {"status": "abandoned"}}
                ),
            ],
        ),
        Proposal(
            proposal_id="b8",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "t", "value": "v", "source": "user"},
                    },
                )
            ],
        ),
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
            Proposal(
                proposal_id=f"g{index}",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "fact",
                            "fields": {
                                "type": f"t{index}",
                                "value": f"v{index}",
                                "source": "model",
                            },
                        },
                    )
                ],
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
    return [
        node.entries[entry_id]
        for entry_id in sorted(node.entries)
        if node.entries[entry_id].fields.get("type") == entry_type
    ]


SCENARIOS: dict[str, Callable[[str], dict[str, Any]]] = {
    "stale_review_rewrite": lambda profile: _stale_review(profile, "rewrite"),
    "stale_review_confirm": lambda profile: _stale_review(profile, "confirm"),
    "bad_proposals": _bad_proposals,
    "growth": _growth,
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
    header = (
        "scenario",
        "profile",
        "steps",
        "rendered_chars",
        "rejection_chars",
        "events",
        "entries",
    )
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
        "Sizes are characters, not tokens. Generated by `python -m agentstate.probe`.",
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
