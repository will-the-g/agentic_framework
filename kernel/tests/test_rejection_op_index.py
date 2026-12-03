"""Guarantee: every refusal names the operation that caused it.

Guarantees guarded here:
- a refusal raised while an alias is resolved carries the index of that operation;
- in a multi-operation proposal the refusal names the bad operation, whichever
  stage refuses it.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import FakeClock, build_seeded_root
from statekernel import Operation, Proposal, Rejection, Runtime


def _good_operation(index: int) -> Operation:
    """An operation that applies whatever the state is."""
    return Operation(
        type="add_entry",
        parameters={
            "kind": "fact",
            "fields": {"type": "t", "value": index, "source": "model"},
        },
    )


def _update(entry_id: object) -> Operation:
    """An update of the given entry, which may be an id or an alias."""
    return Operation(type="update_entry", parameters={"id": entry_id, "fields": {"value": "x"}})


BAD_OPERATIONS: dict[str, Operation] = {
    "unknown_entry": _update(404),
    "unknown_ref": _update({"ref": "nope"}),
    "bad_ref_syntax": _update({"ref": "Not An Alias"}),
    "invalid_parameter_type": _update("one"),
    "unknown_operation_type": Operation(type="not_an_operation", parameters={}),
    "not_a_goal": Operation(
        type="add_entry",
        parameters={
            "kind": "task",
            "fields": {"goal_id": 2, "description": "T", "assigned_to": "planner"},
        },
    ),
}


def test_a_refusal_in_the_second_operation_names_it(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[_good_operation(0), _update({"ref": "nope"})],
            )
        )

    assert error.value.rule == "unknown_ref"
    assert error.value.op_index == 1


@settings(max_examples=200, deadline=None)
@given(good=st.integers(min_value=0, max_value=3), kind=st.sampled_from(sorted(BAD_OPERATIONS)))
def test_every_refusal_names_the_bad_operation(good: int, kind: str) -> None:
    runtime = Runtime(build_seeded_root(), clock=FakeClock())
    operations = [_good_operation(index) for index in range(good)]
    operations.append(BAD_OPERATIONS[kind])

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(Proposal(proposal_id="p1", operations=operations))

    assert error.value.op_index == good


@settings(max_examples=50, deadline=None)
@given(good=st.integers(min_value=0, max_value=3))
def test_a_refused_proposal_leaves_the_state_untouched(good: int) -> None:
    runtime = Runtime(build_seeded_root(), clock=FakeClock())
    before = runtime.root.model_dump(mode="json")

    with pytest.raises(Rejection):
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[_good_operation(index) for index in range(good)]
                + [_update({"ref": "nope"})],
            )
        )

    assert runtime.root.model_dump(mode="json") == before
