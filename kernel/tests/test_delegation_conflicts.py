"""Guarantee: a result whose seed moved on is flagged, and a delegation is refused well.

Guarantees guarded here:
- a seed the parent superseded before the delivery is flagged as a conflict;
- a seed the parent retracted is flagged as well;
- a seed the child updated still traces back to the parent's entry;
- an untouched seed raises no conflict;
- a duplicate child name, a bad child name and an unknown profile are refused;
- a node that was never delegated may not deliver a result;
- a seed that is not valid is refused.
"""

from __future__ import annotations

import pytest

from statekernel import Operation, Proposal, Rejection, Runtime


def _delegate(runtime: Runtime, child_id: str = "worker", **extra) -> None:
    params = {"child_id": child_id, "brief": f"work on {child_id}"}
    params.update(extra)
    runtime.apply_proposal(
        Proposal(
            proposal_id=f"delegate_{child_id}",
            operations=[Operation(type="delegate", parameters=params)],
        )
    )


def _deliver(runtime: Runtime, child_id: str, item_ids: list[int]) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="deliver",
            target_partition_id=child_id,
            source_partition_id=child_id,
            operations=[
                Operation(
                    type="submit_result",
                    parameters={
                        "summary": "done",
                        "items": item_ids,
                        "status": "completed",
                    },
                )
            ],
        )
    )


def _result(runtime: Runtime):
    return next(entry for entry in runtime.root.entries.values() if entry.kind == "result")


def _seed_copy(runtime: Runtime, child_id: str = "worker"):
    """The child's copy of the seeded fact."""
    return next(
        entry
        for entry in runtime.root.substates[child_id].entries.values()
        if entry.seeded_from is not None
    )


def _supersede_the_seed(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "moved on"}}
                )
            ],
        )
    )


def test_a_superseded_seed_is_flagged(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])
    _supersede_the_seed(runtime)

    _deliver(runtime, "worker", [_seed_copy(runtime).id])

    conflicts = _result(runtime).fields["conflicts"]
    assert conflicts == [{"item": 0, "parent_entry": 2, "reason": "seed_superseded"}]


def test_a_retracted_seed_is_flagged(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[Operation(type="retract_entry", parameters={"id": 2, "reason": "gone"})],
        )
    )

    _deliver(runtime, "worker", [_seed_copy(runtime).id])

    conflicts = _result(runtime).fields["conflicts"]
    assert conflicts == [{"item": 0, "parent_entry": 2, "reason": "seed_retracted"}]


def test_a_seed_the_child_updated_still_traces_back(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])
    seed_copy = _seed_copy(runtime)
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            target_partition_id="worker",
            source_partition_id="worker",
            operations=[
                Operation(
                    type="update_entry",
                    parameters={"id": seed_copy.id, "fields": {"value": "the child's own version"}},
                )
            ],
        )
    )
    _supersede_the_seed(runtime)

    _deliver(runtime, "worker", [seed_copy.id])

    conflicts = _result(runtime).fields["conflicts"]
    assert conflicts == [{"item": 0, "parent_entry": 2, "reason": "seed_superseded"}]


def test_an_untouched_seed_raises_no_conflict(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])

    _deliver(runtime, "worker", [_seed_copy(runtime).id])

    assert _result(runtime).fields["conflicts"] == []


def test_a_duplicate_child_name_is_refused(runtime: Runtime) -> None:
    _delegate(runtime, "worker")

    with pytest.raises(Rejection) as error:
        _delegate(runtime, "worker")

    assert error.value.stage == "semantics"
    assert error.value.rule == "duplicate_partition"


def test_a_bad_child_name_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        _delegate(runtime, "Worker One")

    assert error.value.stage == "parameters"
    assert error.value.rule == "bad_child_id"


def test_an_unknown_profile_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        _delegate(runtime, "worker", profile="nonexistent")

    assert error.value.stage == "references"
    assert error.value.rule == "unknown_profile"


def test_a_node_that_was_never_delegated_may_not_deliver(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="submit_result",
                        parameters={"summary": "done", "items": [], "status": "completed"},
                    )
                ],
            )
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == "not_a_child"


def test_a_seed_that_is_not_valid_is_refused(runtime: Runtime) -> None:
    _supersede_the_seed(runtime)

    with pytest.raises(Rejection) as error:
        _delegate(runtime, "worker", seeds=[2])

    assert error.value.stage == "semantics"
    assert error.value.rule == "not_valid"
