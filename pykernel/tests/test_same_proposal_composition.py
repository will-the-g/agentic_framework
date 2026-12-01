"""Guarantee: one proposal can create a goal and a task that refers to it."""

from __future__ import annotations

from agentstate import Operation, Proposal, Runtime


def test_a_task_may_refer_to_a_goal_created_in_the_same_proposal(runtime: Runtime) -> None:
    """Ids are sequential, so the caller can name the goal the framework will allocate."""
    goal_id = runtime.root.next_id

    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "goal",
                        "fields": {"description": "Ship the kernel", "priority": "high"},
                    },
                ),
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "task",
                        "fields": {
                            "goal_id": goal_id,
                            "description": "Write the docs",
                            "assigned_to": "planner",
                        },
                    },
                ),
            ],
        )
    )

    assert runtime.root.entries[goal_id].kind == "goal"
    assert runtime.root.entries[goal_id + 1].kind == "task"
    assert runtime.root.entries[goal_id + 1].fields["goal_id"] == goal_id


def test_a_task_may_depend_on_a_fact_created_in_the_same_proposal(runtime: Runtime) -> None:
    fact_id = runtime.root.next_id

    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "market", "value": "growing", "source": "model"},
                    },
                ),
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "task",
                        "fields": {
                            "goal_id": 1,
                            "description": "Check the market",
                            "assigned_to": "planner",
                        },
                        "depends_on": [fact_id],
                    },
                ),
            ],
        )
    )

    task = runtime.root.entries[fact_id + 1]
    assert task.depends_on == [fact_id]
