"""Guarantee: one proposal can create a goal and a task that refers to it by alias."""

from __future__ import annotations

from typing import Any

from statekernel import Operation, Proposal, Runtime


def _entry(runtime: Runtime, kind: str, description: str) -> Any:
    return next(
        entry
        for entry in runtime.node.entries.values()
        if entry.kind == kind and entry.fields.get("description") == description
    )


def test_a_task_may_refer_to_a_goal_created_in_the_same_proposal(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "goal",
                        "fields": {"description": "Ship the kernel", "priority": "high"},
                        "ref": "ship",
                    },
                ),
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "task",
                        "fields": {
                            "goal_id": {"ref": "ship"},
                            "description": "Write the docs",
                            "assigned_to": "planner",
                        },
                    },
                ),
            ],
        )
    )

    goal = _entry(runtime, "goal", "Ship the kernel")
    task = _entry(runtime, "task", "Write the docs")
    assert task.fields["goal_id"] == goal.id


def test_a_task_may_depend_on_a_fact_created_in_the_same_proposal(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "market", "value": "growing", "source": "model"},
                        "ref": "market",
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
                        "depends_on": [{"ref": "market"}],
                    },
                ),
            ],
        )
    )

    fact = next(
        entry for entry in runtime.node.entries.values() if entry.fields.get("type") == "market"
    )
    task = _entry(runtime, "task", "Check the market")
    assert task.depends_on == [fact.id]
