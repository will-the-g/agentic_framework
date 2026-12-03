"""Guarantee: a caller-supplied id is rejected with the explicit rule id_supplied."""

from __future__ import annotations

import pytest

from statekernel import Operation, Proposal, Rejection, Runtime


def test_add_entry_with_a_supplied_id_is_rejected(runtime: Runtime) -> None:
    before = runtime.node.model_dump(mode="json")

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "goal",
                            "fields": {"description": "G", "priority": "low"},
                            "id": 99,
                        },
                    )
                ],
            )
        )

    assert error.value.stage == "parameters"
    assert error.value.rule == "id_supplied"
    assert error.value.field == "id"
    assert runtime.node.model_dump(mode="json") == before


def test_the_id_rule_is_reported_before_the_unknown_field_rule(runtime: Runtime) -> None:
    """A supplied id is reported as id_supplied, not as an unknown parameter."""
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "goal",
                            "fields": {"description": "G", "priority": "low"},
                            "id": 99,
                        },
                    )
                ],
            )
        )

    assert error.value.rule == "id_supplied"
    assert error.value.rule != "unknown_parameter"
