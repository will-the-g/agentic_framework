"""Guarantee: the old TypeScript simulation reproduces exactly in the Python kernel.

The scenario is the one in ``state/runtime_integration_simulation.ts``: a pre-seeded
goal, fact and task, then two proposals that add facts and a task, update a task and
record a tool call.
"""

from __future__ import annotations

from conftest import FakeClock
from statekernel import (
    Node,
    Operation,
    Proposal,
    Runtime,
    build_view,
    make_entry,
    render,
    replay,
    state_hash,
)


def _initial_state() -> Node:
    return Node(
        partition_id="root",
        entries={
            1: make_entry(
                "goal",
                {"description": "Prepare a product launch brief", "priority": "high"},
                1,
            ),
            2: make_entry(
                "fact",
                {
                    "type": "user_context",
                    "value": "Audience is small businesses in North America",
                    "source": "user",
                },
                2,
            ),
            3: make_entry(
                "task",
                {
                    "goal_id": 1,
                    "description": "Draft the first version of the launch brief",
                    "assigned_to": "planner",
                },
                3,
            ),
        },
    )


def _proposal_one() -> Proposal:
    return Proposal(
        proposal_id="proposal_1",
        operations=[
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {
                        "type": "market_signal",
                        "value": "Segment is growing quickly in Q2",
                        "source": "model",
                    },
                },
            ),
            Operation(
                type="add_entry",
                parameters={
                    "kind": "task",
                    "fields": {
                        "goal_id": 1,
                        "description": "Collect 3 competitor positioning examples",
                        "assigned_to": "planner",
                    },
                },
            ),
        ],
    )


def _proposal_two() -> Proposal:
    return Proposal(
                author="tool",
        proposal_id="proposal_2",
        operations=[
            Operation(
                type="update_entry", parameters={"id": 3, "fields": {"status": "in_progress"}}
            ),
            Operation(
                type="record_tool_request",
                parameters={
                    "tool_name": "market_data_api",
                    "parameters": {"query": "SMB collaboration tool benchmarks"},
                },
            ),
            Operation(
                type="record_tool_result",
                parameters={
                    "tool_name": "market_data_api",
                    "parameters": {"query": "SMB collaboration tool benchmarks"},
                    "status": "completed",
                    "output": {"avg_trial_to_paid_percent": 11, "avg_sales_cycle_days": 24},
                    "error": None,
                },
            ),
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {
                        "type": "benchmark",
                        "value": "Observed conversion range is 8-14%",
                        "source": "tool",
                    },
                },
            ),
        ],
    )


def _valid_entries(node: Node) -> list:
    return [entry for entry in node.entries.values() if entry.validity == "valid"]


def _entries(node: Node) -> dict:
    return {entry_id: entry.model_copy(deep=True) for entry_id, entry in node.entries.items()}


def _tool_calls(node: Node) -> int:
    return len([event for event in node.events if event.type == "record_tool_request"])


def test_the_simulation_reaches_the_expected_final_state() -> None:
    runtime = Runtime(_initial_state(), clock=FakeClock())

    runtime.apply_proposal(_proposal_one())
    runtime.apply_proposal(_proposal_two())

    snapshot = runtime.node
    valid = _valid_entries(snapshot)
    assert snapshot.version == 2
    assert len([entry for entry in valid if entry.kind == "goal"]) == 1
    assert len([entry for entry in valid if entry.kind == "fact"]) == 3
    assert len([entry for entry in valid if entry.kind == "task"]) == 2
    assert _tool_calls(snapshot) == 1


def test_replay_matches_the_live_state_at_every_version() -> None:
    runtime = Runtime(_initial_state(), clock=FakeClock())
    snapshots = {0: _entries(runtime.node)}

    runtime.apply_proposal(_proposal_one())
    snapshots[1] = _entries(runtime.node)
    runtime.apply_proposal(_proposal_two())
    snapshots[2] = _entries(runtime.node)

    snapshot = runtime.node
    assert sorted(snapshot.version_index) == [0, 1, 2]
    for version, expected in snapshots.items():
        rebuilt = replay(snapshot, version)
        assert rebuilt.entries == expected
        assert state_hash(rebuilt) == snapshot.version_index[version]
    final = replay(snapshot, 2)
    assert final.version == snapshot.version


def test_the_prompt_shows_the_state_of_the_simulation() -> None:
    runtime = Runtime(_initial_state(), clock=FakeClock())
    runtime.apply_proposal(_proposal_one())
    runtime.apply_proposal(_proposal_two())

    prompt = render(build_view(runtime.node))

    assert "Current Version: 2" in prompt
    assert "Goal (ID: 1, Priority: high): Prepare a product launch brief" in prompt
    assert "Fact (ID: 2, source: user): Audience is small businesses in North America" in prompt
    assert "Observed conversion range is 8-14%" in prompt
    assert "status: in_progress" in prompt
    assert "Collect 3 competitor positioning examples" in prompt
    assert "- version 2 result: success" in prompt
    assert "- version 1 result: success" in prompt
