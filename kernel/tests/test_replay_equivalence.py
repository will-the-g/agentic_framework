"""Guarantee: replay reproduces the live state at every version, hashes included."""

from __future__ import annotations

from statekernel import Entry, Node, Operation, Proposal, Runtime, replay, state_hash


def _entries(node: Node) -> dict[int, Entry]:
    return {entry_id: entry.model_copy(deep=True) for entry_id, entry in node.entries.items()}


def test_replay_matches_the_live_state_at_every_version(runtime: Runtime) -> None:
    snapshots = {0: _entries(runtime.node)}
    proposals = [
        [
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {"type": "m", "value": "x", "source": "model"},
                },
            )
        ],
        [
            Operation(
                type="add_entry",
                parameters={
                    "kind": "task",
                    "fields": {"goal_id": 1, "description": "T2", "assigned_to": "planner"},
                },
            )
        ],
        [Operation(type="update_entry", parameters={"id": 3, "fields": {"status": "in_progress"}})],
    ]

    for index, operations in enumerate(proposals, start=1):
        runtime.apply_proposal(Proposal(proposal_id=f"p{index}", operations=operations))
        snapshots[index] = _entries(runtime.node)

    live = runtime.node
    assert set(live.version_index) == {0, 1, 2, 3}
    for version, expected in snapshots.items():
        rebuilt = replay(live, version)
        assert rebuilt.entries == expected
        assert state_hash(rebuilt) == live.version_index[version]


def test_replay_of_version_zero_returns_the_pre_seeded_genesis(runtime: Runtime) -> None:
    """The genesis snapshot holds the pre-seeded entries, which no event created."""
    live = runtime.node
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={"kind": "goal", "fields": {"description": "G", "priority": "low"}},
                )
            ],
        )
    )

    rebuilt = replay(runtime.node, 0)
    assert rebuilt.entries == _entries(live)
    assert set(rebuilt.entries) == {1, 2, 3}
    assert state_hash(rebuilt) == live.version_index[0]


def test_replay_reproduces_a_superseded_fact(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "a newer value"}}
                )
            ],
        )
    )
    live = runtime.node
    rebuilt = replay(live, live.version)

    assert rebuilt.entries == _entries(live)
    superseded = [entry for entry in rebuilt.entries.values() if entry.validity == "superseded"]
    assert [entry.id for entry in superseded] == [2]
