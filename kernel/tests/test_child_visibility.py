"""Guarantee: a child can see that its delegation closed, and why it was refused.

Guarantees guarded here:
- a closed child is refused with the status and the brief of its delegation;
- a child's view starts with the header of its delegation, under both policies;
- a root has no such header;
- the header changes when the delegation is closed.
"""

from __future__ import annotations

import pytest

from statekernel import (
    LEAN_PROFILE,
    Operation,
    Proposal,
    Rejection,
    Runtime,
)


def _delegate(
    runtime: Runtime, child_id: str = "worker", brief: str = "look at the market"
) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id=f"delegate_{child_id}",
            operations=[
                Operation(
                    type="delegate",
                    parameters={"child_id": child_id, "brief": brief},
                )
            ],
        )
    )


def _close(runtime: Runtime, child_id: str = "worker") -> None:
    delegation = next(
        entry
        for entry in runtime.root.entries.values()
        if entry.kind == "delegation" and entry.fields["child_id"] == child_id
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="close",
            operations=[
                Operation(
                    type="close_delegation",
                    parameters={"id": delegation.id, "status": "timed_out"},
                )
            ],
        )
    )


def _child_write(child_id: str = "worker") -> Proposal:
    return Proposal(
        proposal_id="child_write",
        target_partition_id=child_id,
        source_partition_id=child_id,
        operations=[
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {"type": "t", "value": "v", "source": "model"},
                },
            )
        ],
    )


def test_a_closed_child_is_refused_with_the_status_and_the_brief(runtime: Runtime) -> None:
    _delegate(runtime)
    _close(runtime)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(_child_write())

    assert error.value.stage == "references"
    assert error.value.rule == "child_closed"
    assert "timed_out" in error.value.message
    assert "look at the market" in error.value.message
    assert error.value.expected is not None
    assert "timed_out" in error.value.expected
    assert "look at the market" in error.value.expected


def test_a_child_view_starts_with_the_header_of_its_delegation(runtime: Runtime) -> None:
    _delegate(runtime)

    annotated = runtime.render_prompt("worker")

    assert annotated.startswith("DELEGATION (status pending): look at the market")


def test_the_compact_child_view_starts_with_its_delegation(runtime: Runtime) -> None:
    _delegate(runtime)
    lean = Runtime(runtime.root.model_copy(deep=True), profile=LEAN_PROFILE)

    compact = lean.render_prompt("worker")

    assert compact.startswith("[delegation pending]")


def test_a_root_view_has_no_delegation_header(runtime: Runtime) -> None:
    text = runtime.render_prompt()

    assert not text.startswith("DELEGATION")
    assert text.startswith("SYSTEM STATE")


def test_the_header_changes_when_the_delegation_is_closed(runtime: Runtime) -> None:
    _delegate(runtime)
    before = runtime.render_prompt("worker")

    _close(runtime)
    after = runtime.render_prompt("worker")

    assert "status pending" in before
    assert "status timed_out" in after
