"""Guarantee: the kernel checks the structure of a task, not its meaning.

Whether a task belongs to a goal that is still open is the model's judgement. The
kernel only checks that the goal a task names is a goal at all.
"""

from __future__ import annotations

import pytest

from statekernel import Operation, Proposal, Rejection, Runtime


def _complete_the_goal(runtime: Runtime) -> None:
    """Close the seeded goal."""
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 1, "fields": {"status": "completed"}}
                )
            ],
        )
    )


def _abandon_the_goal(runtime: Runtime) -> None:
    """Abandon the seeded goal."""
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 1, "fields": {"status": "abandoned"}}
                )
            ],
        )
    )


def test_a_task_may_be_added_to_a_closed_goal(runtime: Runtime) -> None:
    _complete_the_goal(runtime)

    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "task",
                        "fields": {
                            "goal_id": 1,
                            "description": "Still worth doing",
                            "assigned_to": "planner",
                        },
                    },
                )
            ],
        )
    )

    assert runtime.node.version == 2


def test_a_task_may_be_done_while_its_goal_is_abandoned(runtime: Runtime) -> None:
    _abandon_the_goal(runtime)

    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(type="update_entry", parameters={"id": 3, "fields": {"status": "done"}})
            ],
        )
    )

    assert runtime.node.entries[3].fields["status"] == "done"


def test_a_task_whose_goal_is_not_a_goal_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "task",
                            "fields": {
                                "goal_id": 2,
                                "description": "A task under a fact",
                                "assigned_to": "planner",
                            },
                        },
                    )
                ],
            )
        )

    assert error.value.stage == "references"
    assert error.value.rule == "not_a_goal"
