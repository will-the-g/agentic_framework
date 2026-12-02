"""Guarantee: a malformed stored event is refused on replay instead of being applied."""

from __future__ import annotations

import pytest

from statekernel import Event, Operation, Proposal, Rejection, Runtime, replay


def _apply_one(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "goal",
                        "fields": {"description": "G", "priority": "low"},
                    },
                )
            ],
        )
    )


def test_an_event_with_a_bad_field_is_rejected(runtime: Runtime) -> None:
    _apply_one(runtime)
    runtime.root.events.append(
        Event.model_construct(
            event_id="broken",
            version_id="not-an-integer",
            type="add_entry",
            author="model",
            operation={"type": "add_entry", "parameters": {}},
            result="success",
            timestamp="2026-01-01T00:00:00",
            proposal_id="p2",
        )
    )

    with pytest.raises(Rejection) as error:
        replay(runtime.root, runtime.root.version)
    assert error.value.rule == "malformed_event"


def test_an_event_without_a_concrete_operation_is_rejected(runtime: Runtime) -> None:
    _apply_one(runtime)
    runtime.root.events.append(
        Event.model_construct(
            event_id="broken",
            version_id=1,
            type="add_entry",
            author="model",
            operation={},
            result="success",
            timestamp="2026-01-01T00:00:00",
            proposal_id="p2",
        )
    )

    with pytest.raises(Rejection) as error:
        replay(runtime.root, runtime.root.version)
    assert error.value.rule == "malformed_event"


def test_an_event_that_contradicts_its_operation_is_rejected(runtime: Runtime) -> None:
    _apply_one(runtime)
    runtime.root.events.append(
        Event.model_construct(
            event_id="broken",
            version_id=1,
            type="goal_update",
            author="model",
            operation={"type": "add_entry", "parameters": {}},
            result="success",
            timestamp="2026-01-01T00:00:00",
            proposal_id="p2",
        )
    )

    with pytest.raises(Rejection) as error:
        replay(runtime.root, runtime.root.version)
    assert error.value.rule == "malformed_event"
