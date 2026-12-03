"""Guarantee: a refusal names the stage that refused it, and the stages run in order.

A refusal raised while an operation is being applied also names that operation.
"""

from __future__ import annotations

import pytest

from statekernel import Operation, PolicyDecision, Proposal, Rejection, Runtime


def _goal_fields() -> dict[str, str]:
    return {"description": "G", "priority": "low"}


@pytest.mark.parametrize(
    ("proposal", "expected_stage"),
    [
        pytest.param(
            Proposal(proposal_id="", operations=[Operation(type="add_entry", parameters={})]),
            "structure",
            id="structure",
        ),
        pytest.param(
            Proposal(
                proposal_id="p", operations=[Operation(type="not_an_operation", parameters={})]
            ),
            "operation_types",
            id="operation_types",
        ),
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={"kind": "goal", "fields": _goal_fields(), "id": 7},
                    )
                ],
            ),
            "parameters",
            id="parameters",
        ),
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 404, "fields": {"description": "x"}}
                    )
                ],
            ),
            "references",
            id="references",
        ),
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 1, "fields": {"status": "completed"}}
                    ),
                    Operation(
                        type="update_entry", parameters={"id": 1, "fields": {"status": "abandoned"}}
                    ),
                ],
            ),
            "semantics",
            id="semantics",
        ),
    ],
)
def test_each_failure_reports_its_stage(
    runtime: Runtime, proposal: Proposal, expected_stage: str
) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(proposal)
    assert error.value.stage == expected_stage


def test_policy_refusal_reports_the_policy_stage(seeded_root, clock) -> None:
    def deny(_proposal: Proposal, _node) -> PolicyDecision:
        return PolicyDecision(decision="deny", reason="not allowed")

    runtime = Runtime(seeded_root, clock=clock, policy=deny)
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="add_entry", parameters={"kind": "goal", "fields": _goal_fields()}
                    )
                ],
            )
        )
    assert error.value.stage == "policy"


def test_the_earliest_stage_wins(runtime: Runtime) -> None:
    """A proposal that could fail at several stages reports the first one."""
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="",
                operations=[Operation(type="not_an_operation", parameters={"id": 7})],
            )
        )
    assert error.value.stage == "structure"

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="update_entry",
                        parameters={"id": 404, "fields": {"status": "nonsense"}},
                    )
                ],
            )
        )
    assert error.value.stage == "references"


def test_a_refusal_names_the_operation_that_caused_it(runtime: Runtime) -> None:
    """A refusal raised while an operation is applied names that operation."""
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "fact",
                            "fields": {"type": "t", "value": "v", "source": "model"},
                        },
                    ),
                    Operation(
                        type="update_entry",
                        parameters={"id": {"ref": "nope"}, "fields": {"value": "x"}},
                    ),
                ],
            )
        )

    assert error.value.rule == "unknown_ref"
    assert error.value.op_index == 1
