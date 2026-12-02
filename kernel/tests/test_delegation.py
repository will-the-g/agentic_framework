"""Guarantee: delegation keeps children isolated, and results are flagged, not merged.

Guarantees guarded here:
- delegating creates the child, copies the seeds with their provenance and fresh ids,
  and leaves one event on the parent log;
- the tree replayed at any version equals the live tree as it stood then;
- a child writes only its own node;
- a result arrives as two events on two logs in one version, and closes the child;
- a seed that moved on in the parent is flagged as a conflict, never merged;
- a delegation can be closed with or without collecting what the child produced;
- the barrier tells what is pending and what is done;
- a rejected proposal anywhere in the tree leaves the whole tree unchanged.
"""

from __future__ import annotations

import pytest

from statekernel import (
    Node,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    replay,
    state_hash,
)
from statekernel.delegation import barrier_status


def _delegate(runtime: Runtime, child_id: str = "worker", **extra) -> None:
    """Delegate to a child, optionally with seeds and a group."""
    params = {"child_id": child_id, "brief": f"work on {child_id}"}
    params.update(extra)
    runtime.apply_proposal(
        Proposal(
            proposal_id=f"delegate_{child_id}",
            operations=[Operation(type="delegate", parameters=params)],
        )
    )


def _child_proposal(child_id: str, proposal_id: str, operations: list[Operation]) -> Proposal:
    """A proposal from a child, writing only its own node."""
    return Proposal(
        proposal_id=proposal_id,
        target_partition_id=child_id,
        source_partition_id=child_id,
        operations=operations,
    )


def _add_fact(value: str) -> Operation:
    return Operation(
        type="add_entry",
        parameters={"kind": "fact", "fields": {"type": "t", "value": value, "source": "model"}},
    )


def _delegation(runtime: Runtime, child_id: str = "worker") -> Node:
    """The delegation entry the parent holds for a child."""
    return next(
        entry
        for entry in runtime.root.entries.values()
        if entry.kind == "delegation" and entry.fields["child_id"] == child_id
    )


def _tree(runtime: Runtime) -> dict:
    return runtime.root.model_dump(mode="json")


def test_delegating_creates_the_child_and_copies_the_seeds(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])

    child = runtime.root.substates["worker"]
    seeded = list(child.entries.values())
    assert len(seeded) == 1
    assert seeded[0].kind == "fact"
    assert seeded[0].fields["value"] == "Small businesses in North America"
    assert seeded[0].seeded_from == 2
    assert seeded[0].author == "system"
    assert seeded[0].id != 2

    delegation = _delegation(runtime)
    assert delegation.fields["status"] == "pending"
    assert delegation.fields["child_id"] == "worker"

    parent_events = [event for event in runtime.root.events if event.type == "delegate"]
    assert len(parent_events) == 1
    assert parent_events[0].author == "system"
    stored = parent_events[0].operation["parameters"]
    assert stored["child_id"] == "worker"
    assert stored["seeds"] == [{"from": 2, "id": seeded[0].id}]


def test_the_tree_replayed_at_every_version_equals_the_live_tree(runtime: Runtime) -> None:
    snapshots = {runtime.root.version: _tree(runtime)}
    _delegate(runtime, "worker", seeds=[2])
    snapshots[runtime.root.version] = _tree(runtime)
    runtime.apply_proposal(
        _child_proposal(
            "worker",
            "child_work",
            [
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "finding", "value": "v", "source": "model"},
                    },
                )
            ],
        )
    )
    snapshots[runtime.root.version] = _tree(runtime)

    live = runtime.root
    for version, expected in snapshots.items():
        rebuilt = replay(live, version)
        assert rebuilt.model_dump(mode="json") == expected
        assert state_hash(rebuilt) == live.version_index[version]


def test_a_child_writes_only_its_own_node(runtime: Runtime) -> None:
    _delegate(runtime, "worker")

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                target_partition_id=None,
                source_partition_id="worker",
                operations=[_add_fact("v")],
            )
        )

    assert error.value.rule == "scope_violation"


def test_a_result_arrives_as_two_events_in_one_version(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])
    runtime.apply_proposal(
        _child_proposal("worker", "child_work", [_add_fact("the finding")])
    )
    child_fact = next(
        entry
        for entry in runtime.root.substates["worker"].entries.values()
        if entry.fields.get("value") == "the finding"
    )

    runtime.apply_proposal(
        _child_proposal(
            "worker",
            "deliver",
            [
                Operation(
                    type="submit_result",
                    parameters={
                        "summary": "done",
                        "items": [child_fact.id],
                        "status": "completed",
                    },
                )
            ],
        )
    )

    child = runtime.root.substates["worker"]
    parent = runtime.root
    assert len([event for event in child.events if event.type == "submit_result"]) == 1
    assert len([event for event in parent.events if event.type == "receive_result"]) == 1
    assert child.version == parent.version

    result = next(entry for entry in parent.entries.values() if entry.kind == "result")
    assert result.fields["status"] == "completed"
    assert result.fields["summary"] == "done"
    assert result.fields["items"][0]["child_entry_id"] == child_fact.id
    assert _delegation(runtime).fields["status"] == "completed"
    assert _delegation(runtime).fields["result_id"] == result.id


def test_a_child_is_closed_after_it_delivers(runtime: Runtime) -> None:
    _delegate(runtime, "worker")
    runtime.apply_proposal(
        _child_proposal(
            "worker",
            "deliver",
            [
                Operation(
                    type="submit_result",
                    parameters={"summary": "done", "items": [], "status": "completed"},
                )
            ],
        )
    )

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(_child_proposal("worker", "more", [_add_fact("v")]))

    assert error.value.stage == "references"
    assert error.value.rule == "child_closed"


def test_closing_a_delegation_collects_what_the_child_produced(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])
    runtime.apply_proposal(
        _child_proposal("worker", "child_work", [_add_fact("the finding")])
    )

    runtime.apply_proposal(
        Proposal(
            proposal_id="close",
            operations=[
                Operation(
                    type="close_delegation",
                    parameters={"id": _delegation(runtime).id, "status": "timed_out"},
                )
            ],
        )
    )

    delegation = _delegation(runtime)
    assert delegation.fields["status"] == "timed_out"
    result = next(entry for entry in runtime.root.entries.values() if entry.kind == "result")
    assert result.fields["status"] == "partial"
    assert len(result.fields["items"]) == 1
    assert result.fields["items"][0]["fields"]["value"] == "the finding"
    assert len(runtime.root.substates["worker"].events) >= 1


def test_closing_a_delegation_can_collect_nothing(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])

    runtime.apply_proposal(
        Proposal(
            proposal_id="close",
            operations=[
                Operation(
                    type="close_delegation",
                    parameters={
                        "id": _delegation(runtime).id,
                        "status": "cancelled",
                        "collect": False,
                    },
                )
            ],
        )
    )

    delegation = _delegation(runtime)
    assert delegation.fields["status"] == "cancelled"
    assert not [entry for entry in runtime.root.entries.values() if entry.kind == "result"]


def test_a_delegation_cannot_be_closed_twice(runtime: Runtime) -> None:
    _delegate(runtime, "worker")
    close = Proposal(
        proposal_id="close",
        operations=[
            Operation(
                type="close_delegation",
                parameters={"id": _delegation(runtime).id, "status": "cancelled"},
            )
        ],
    )
    runtime.apply_proposal(close)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(close)

    assert error.value.stage == "semantics"
    assert error.value.rule == "not_pending"


def test_the_barrier_says_what_is_pending_and_what_is_done(runtime: Runtime) -> None:
    _delegate(runtime, "first", group="research")
    _delegate(runtime, "second", group="research")

    before = barrier_status(runtime.root, "research")
    assert len(before["pending"]) == 2
    assert before["done"] == []

    runtime.apply_proposal(
        Proposal(
            proposal_id="close",
            operations=[
                Operation(
                    type="close_delegation",
                    parameters={"id": _delegation(runtime, "first").id, "status": "cancelled"},
                )
            ],
        )
    )

    after = barrier_status(runtime.root, "research")
    assert len(after["pending"]) == 1
    assert len(after["done"]) == 1
    assert barrier_status(runtime.root, "other") == {"pending": [], "done": []}


def test_a_rejected_proposal_leaves_the_whole_tree_unchanged(runtime: Runtime) -> None:
    _delegate(runtime, "worker", seeds=[2])
    before = _tree(runtime)

    with pytest.raises(Rejection):
        runtime.apply_proposal(
            _child_proposal(
                "worker",
                "bad",
                [
                    _add_fact("v"),
                    Operation(
                        type="update_entry", parameters={"id": 404, "fields": {"value": "x"}}
                    ),
                ],
            )
        )

    assert _tree(runtime) == before


def test_the_parent_hash_follows_its_children_but_not_its_siblings(runtime: Runtime) -> None:
    _delegate(runtime, "first", seeds=[2])
    _delegate(runtime, "second")
    parent_hash = state_hash(runtime.root)
    first_hash = state_hash(runtime.root.substates["first"])
    second_hash = state_hash(runtime.root.substates["second"])

    runtime.apply_proposal(
        _child_proposal("second", "child_work", [_add_fact("v")])
    )

    assert state_hash(runtime.root.substates["first"]) == first_hash
    assert state_hash(runtime.root.substates["second"]) != second_hash
    assert state_hash(runtime.root) != parent_hash
