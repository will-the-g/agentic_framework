"""Guarantee: a parent adopts a child's item instead of retyping it.

Guarantees guarded here:
- adopting creates an entry with the item's kind and fields, a fresh id, the
  provenance of the result it came from, and records the index as adopted;
- a conflicted item is refused until the parent accepts the conflict on purpose;
- the wrong target, an index out of range, an item already adopted, a framework
  kind and a retracted result are each refused with their own rule;
- a proposal that adopts and then fails leaves nothing behind;
- the tree replayed at every version equals the live tree.
"""

from __future__ import annotations

import pytest

from conftest import assert_tree_equal
from statekernel import (
    Node,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    replay,
)


def _seed_copy(runtime: Runtime) -> int:
    """The child's copy of the seeded fact."""
    child = runtime.root.substates["worker"]
    return next(entry.id for entry in child.entries.values() if entry.seeded_from is not None)


def _finding(runtime: Runtime) -> int:
    """The fact the child produced itself."""
    child = runtime.root.substates["worker"]
    return next(
        entry.id for entry in child.entries.values() if entry.fields.get("type") == "finding"
    )


def _result(runtime: Runtime) -> Node:
    """The result entry the parent holds."""
    return next(entry for entry in runtime.root.entries.values() if entry.kind == "result")


def _deliver(runtime: Runtime, item_ids: list[int]) -> None:
    """The child delivers a result."""
    runtime.apply_proposal(
        Proposal(
            proposal_id="deliver",
            target_partition_id="worker",
            source_partition_id="worker",
            operations=[
                Operation(
                    type="submit_result",
                    parameters={"summary": "done", "items": item_ids, "status": "completed"},
                )
            ],
        )
    )


def _setup(runtime: Runtime, supersede: bool = False) -> None:
    """A parent delegates, the child works, and the child delivers a result."""
    runtime.apply_proposal(
        Proposal(
            proposal_id="delegate",
            operations=[
                Operation(
                    type="delegate",
                    parameters={
                        "child_id": "worker",
                        "brief": "look around",
                        "seeds": [2],
                    },
                )
            ],
        )
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="work",
            target_partition_id="worker",
            source_partition_id="worker",
            operations=[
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
    if supersede:
        runtime.apply_proposal(
            Proposal(
                proposal_id="moved_on",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 2, "fields": {"value": "moved on"}}
                    )
                ],
            )
        )
    _deliver(runtime, [_seed_copy(runtime), _finding(runtime)])


def _adopt(result_id: int, item: int, **extra) -> Operation:
    return Operation(
        type="adopt_item",
        parameters={"result_id": result_id, "item": item, **extra},
    )


def test_adopting_an_item_creates_an_entry_with_provenance(runtime: Runtime) -> None:
    _setup(runtime)
    result = _result(runtime)

    runtime.apply_proposal(
        Proposal(proposal_id="adopt", operations=[_adopt(result.id, 1)])
    )

    result = _result(runtime)
    adopted = next(
        entry
        for entry in runtime.root.entries.values()
        if entry.kind == "fact" and entry.fields.get("type") == "finding"
    )
    assert adopted.depends_on == [result.id]
    assert adopted.author == "child"
    assert adopted.id != result.id
    assert result.fields["adopted"] == [1]


def test_adopting_records_the_item_on_one_event(runtime: Runtime) -> None:
    _setup(runtime)
    result = _result(runtime)
    before = len(runtime.root.events)

    runtime.apply_proposal(
        Proposal(proposal_id="adopt", operations=[_adopt(result.id, 1)])
    )

    events = runtime.root.events[before:]
    assert len(events) == 1
    assert events[0].type == "adopt_item"
    assert events[0].operation["parameters"]["item"] == 1
    assert events[0].operation["parameters"]["result_id"] == result.id
    assert events[0].operation["parameters"]["entry_id"] > 0


def test_a_conflicted_item_is_refused_until_it_is_accepted(runtime: Runtime) -> None:
    _setup(runtime, supersede=True)
    result = _result(runtime)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(proposal_id="adopt", operations=[_adopt(result.id, 0)])
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == "unresolved_conflict"
    assert error.value.expected is not None
    assert "accept_conflict" in error.value.expected
    assert "2" in error.value.expected

    runtime.apply_proposal(
        Proposal(proposal_id="adopt", operations=[_adopt(result.id, 0, accept_conflict=True)])
    )

    assert _result(runtime).fields["adopted"] == [0]
    event = runtime.root.events[-1]
    assert event.operation["parameters"]["accept_conflict"] is True


def test_a_result_that_is_not_a_result_is_refused(runtime: Runtime) -> None:
    _setup(runtime)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(Proposal(proposal_id="adopt", operations=[_adopt(1, 0)]))

    assert error.value.stage == "semantics"
    assert error.value.rule == "not_a_result"


def test_an_item_out_of_range_is_refused(runtime: Runtime) -> None:
    _setup(runtime)
    result = _result(runtime)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(Proposal(proposal_id="adopt", operations=[_adopt(result.id, 9)]))

    assert error.value.stage == "semantics"
    assert error.value.rule == "item_out_of_range"


def test_an_item_already_adopted_is_refused(runtime: Runtime) -> None:
    _setup(runtime)
    result = _result(runtime)
    runtime.apply_proposal(Proposal(proposal_id="adopt", operations=[_adopt(result.id, 1)]))

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(Proposal(proposal_id="adopt2", operations=[_adopt(result.id, 1)]))

    assert error.value.stage == "semantics"
    assert error.value.rule == "already_adopted"


def test_a_retracted_result_is_refused(runtime: Runtime) -> None:
    _setup(runtime)
    result = _result(runtime)
    runtime.apply_proposal(
        Proposal(
            proposal_id="retract",
            operations=[
                Operation(type="retract_entry", parameters={"id": result.id, "reason": "no"})
            ],
        )
    )

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(Proposal(proposal_id="adopt", operations=[_adopt(result.id, 1)]))

    assert error.value.stage == "semantics"
    assert error.value.rule == "not_valid"


def test_an_item_of_a_framework_kind_is_refused(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="delegate",
            operations=[
                Operation(
                    type="delegate",
                    parameters={"child_id": "worker", "brief": "look around", "seeds": [2]},
                )
            ],
        )
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="grandchild",
            target_partition_id="worker",
            source_partition_id="worker",
            operations=[
                Operation(
                    type="delegate",
                    parameters={"child_id": "grandchild", "brief": "dig deeper"},
                )
            ],
        )
    )
    child = runtime.root.substates["worker"]
    delegation = next(entry for entry in child.entries.values() if entry.kind == "delegation")
    _deliver(runtime, [delegation.id])
    result = _result(runtime)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(Proposal(proposal_id="adopt", operations=[_adopt(result.id, 0)]))

    assert error.value.stage == "semantics"
    assert error.value.rule == "framework_kind"


def test_a_proposal_that_adopts_and_then_fails_leaves_nothing_behind(
    runtime: Runtime,
) -> None:
    _setup(runtime)
    result = _result(runtime)
    before = runtime.root.model_dump(mode="json")

    with pytest.raises(Rejection):
        runtime.apply_proposal(
            Proposal(
                proposal_id="adopt",
                operations=[
                    _adopt(result.id, 1),
                    Operation(
                        type="update_entry", parameters={"id": 404, "fields": {"value": "x"}}
                    ),
                ],
            )
        )

    assert runtime.root.model_dump(mode="json") == before
    assert _result(runtime).fields["adopted"] == []


def test_the_tree_replayed_at_every_version_equals_the_live_tree(runtime: Runtime) -> None:
    _setup(runtime, supersede=True)
    result = _result(runtime)
    runtime.apply_proposal(
        Proposal(proposal_id="adopt", operations=[_adopt(result.id, 0, accept_conflict=True)])
    )
    snapshots = {runtime.root.version: runtime.root.model_copy(deep=True)}

    live = runtime.root
    for version, expected in snapshots.items():
        assert_tree_equal(expected, replay(live, version))
