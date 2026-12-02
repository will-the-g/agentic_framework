"""Guarantee: a node renders under its own profile, and the delegation renders too.

Guarantees guarded here:
- a lean child under a default parent renders compactly, and the parent does not;
- a child without a profile inherits the nearest ancestor's;
- a delegation and a result render in their own sections;
- a seed is marked in the annotated rendering;
- the feedback a child is refused with comes from the child's profile.
"""

from __future__ import annotations

import pytest

from statekernel import (
    LEAN_PROFILE,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    build_view,
    render,
)


def _delegate(runtime: Runtime, child_id: str = "worker", **extra) -> None:
    params = {"child_id": child_id, "brief": f"work on {child_id}"}
    params.update(extra)
    runtime.apply_proposal(
        Proposal(
            proposal_id=f"delegate_{child_id}",
            operations=[Operation(type="delegate", parameters=params)],
        )
    )


def test_a_lean_child_renders_compactly_under_a_default_parent(runtime: Runtime) -> None:
    _delegate(runtime, "worker", profile="lean", seeds=[2])

    parent_text = runtime.render_prompt()
    child_text = runtime.render_prompt("worker")

    assert "Fact (ID: 2, source: user)" in parent_text
    assert "Fact#5" in child_text


def test_a_child_without_a_profile_inherits_the_nearest_ancestors(
    runtime: Runtime,
) -> None:
    _delegate(runtime, "worker", profile="lean", seeds=[2])
    runtime.apply_proposal(
        Proposal(
            proposal_id="delegate_grandchild",
            target_partition_id="worker",
            source_partition_id="worker",
            operations=[
                Operation(
                    type="delegate",
                    parameters={"child_id": "grandchild", "brief": "deeper", "seeds": [5]},
                )
            ],
        )
    )

    text = runtime.render_prompt("grandchild")

    assert "Fact#" in text
    assert "Small businesses" in text


def test_a_delegation_and_a_result_render_in_their_own_sections(runtime: Runtime) -> None:
    _delegate(runtime, "worker")
    runtime.apply_proposal(
        Proposal(
            proposal_id="deliver",
            target_partition_id="worker",
            source_partition_id="worker",
            operations=[
                Operation(
                    type="submit_result",
                    parameters={"summary": "all done", "items": [], "status": "completed"},
                )
            ],
        )
    )

    text = runtime.render_prompt()

    delegation = next(
        entry for entry in runtime.root.entries.values() if entry.kind == "delegation"
    )
    result = next(entry for entry in runtime.root.entries.values() if entry.kind == "result")
    assert "DELEGATIONS" in text
    assert (
        f"Delegation (ID {delegation.id}, child worker, status completed): work on worker" in text
    )
    assert "RESULTS" in text
    assert (
        f"Result (ID {result.id}, from worker, status completed, 0 items, 0 conflicts): all done"
        in text
    )


def test_a_seed_is_marked_in_the_annotated_rendering(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])

    annotated = render(build_view(runtime.root.substates["worker"]))

    assert "[seeded from parent ID 2]" in annotated


def test_the_compact_rendering_drops_the_seed_marker(seeded_root) -> None:
    runtime = Runtime(seeded_root, profile=LEAN_PROFILE)
    _delegate(runtime, "worker", seeds=[2])

    compact = runtime.render_prompt("worker")

    assert "[seeded from parent ID 2]" not in compact
    assert "Fact#5" in compact


def test_the_feedback_a_child_is_refused_with_comes_from_its_profile(
    runtime: Runtime,
) -> None:
    _delegate(runtime, "worker", profile="lean")

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                target_partition_id="worker",
                source_partition_id="worker",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "delegation",
                            "fields": {"child_id": "other", "brief": "not allowed"},
                        },
                    )
                ],
            )
        )

    feedback = error.value.feedback
    assert feedback is not None
    assert "framework_kind" in feedback
    assert error.value.expected not in feedback
