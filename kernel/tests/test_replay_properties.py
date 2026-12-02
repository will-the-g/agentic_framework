"""Guarantee: replay reproduces the live state and ids stay unique, for any sequence.

The generated program is a list of choices; each choice is turned into operations
that are valid against the state at that moment, so the sequence is always
applicable. References inside one proposal use aliases, never predicted ids.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import FakeClock, build_seeded_root
from statekernel import (
    Entry,
    Node,
    Operation,
    Proposal,
    Runtime,
    attach_child,
    make_entry,
    replay,
    state_hash,
)

CHOICES = (
    "add_goal",
    "add_goal_and_task",
    "add_fact",
    "add_fact_and_link",
    "update_goal",
    "update_fact",
    "retract_task",
    "confirm",
    "tool_call",
)

PROGRAMS = st.lists(st.sampled_from(CHOICES), min_size=1, max_size=10)


def _valid_entries(root: Node, kind: str) -> list[Entry]:
    return [
        entry
        for entry in root.entries.values()
        if entry.kind == kind and entry.validity == "valid"
    ]


def _operations_for(runtime: Runtime, choice: str) -> list[Operation]:
    """The operations for one choice, valid against the state as it stands."""
    root = runtime.root
    goals = _valid_entries(root, "goal")
    facts = _valid_entries(root, "fact")
    tasks = _valid_entries(root, "task")
    if choice == "add_goal":
        return [
            Operation(
                type="add_entry",
                parameters={
                    "kind": "goal",
                    "fields": {"description": "G", "priority": "high"},
                },
            )
        ]
    if choice == "add_goal_and_task":
        return [
            Operation(
                type="add_entry",
                parameters={
                    "kind": "goal",
                    "fields": {"description": "G2", "priority": "high"},
                    "ref": "g",
                },
            ),
            Operation(
                type="add_entry",
                parameters={
                    "kind": "task",
                    "fields": {
                        "goal_id": {"ref": "g"},
                        "description": "T",
                        "assigned_to": "planner",
                    },
                },
            ),
        ]
    if choice == "add_fact":
        return [
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {"type": "t", "value": "v", "source": "model"},
                },
            )
        ]
    if choice == "add_fact_and_link":
        valid_ids = [
            entry_id
            for entry_id in sorted(root.entries)
            if root.entries[entry_id].validity == "valid"
        ]
        if valid_ids:
            return [
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "t", "value": "v", "source": "model"},
                        "ref": "f",
                    },
                ),
                Operation(
                    type="link",
                    parameters={"id": valid_ids[0], "depends_on": [{"ref": "f"}]},
                ),
            ]
    if choice == "update_goal" and goals:
        return [
            Operation(
                type="update_entry",
                parameters={"id": goals[0].id, "fields": {"priority": "medium"}},
            )
        ]
    if choice == "update_fact" and facts:
        return [
            Operation(
                type="update_entry", parameters={"id": facts[0].id, "fields": {"value": "updated"}}
            )
        ]
    if choice == "retract_task" and tasks:
        return [
            Operation(
                type="retract_entry", parameters={"id": tasks[0].id, "reason": "not needed"}
            )
        ]
    if choice == "confirm":
        stale = [entry for entry in root.entries.values() if entry.stale]
        if stale:
            return [Operation(type="confirm_entry", parameters={"id": stale[0].id})]
    return [
        Operation(
            type="record_tool_request",
            parameters={"tool_name": "tool", "parameters": {}},
        )
    ]


def _walk(node: Node) -> list[Node]:
    return [node, *(child for sub in node.substates.values() for child in _walk(sub))]


def _entries(node: Node) -> dict[int, Entry]:
    return {entry_id: entry.model_copy(deep=True) for entry_id, entry in node.entries.items()}


def _runtime() -> Runtime:
    runtime = Runtime(build_seeded_root(), clock=FakeClock())
    attach_child(
        runtime.root,
        Node(
            partition_id="child",
            entries={
                900: make_entry(
                    "fact", {"type": "c", "value": "v", "source": "system"}, 900, author="child"
                )
            },
        ),
    )
    return runtime


@settings(max_examples=200, deadline=None)
@given(program=PROGRAMS)
def test_replay_reproduces_the_live_state_for_any_program(program: list[str]) -> None:
    runtime = _runtime()
    snapshots = {0: _entries(runtime.root)}

    for index, choice in enumerate(program, start=1):
        runtime.apply_proposal(
            Proposal(proposal_id=f"p{index}", operations=_operations_for(runtime, choice))
        )
        snapshots[index] = _entries(runtime.root)

    live = runtime.root
    for version, expected in snapshots.items():
        rebuilt = replay(live, version)
        assert rebuilt.entries == expected
        assert state_hash(rebuilt) == live.version_index[version]


@settings(max_examples=200, deadline=None)
@given(program=PROGRAMS)
def test_ids_stay_unique_across_the_tree_for_any_program(program: list[str]) -> None:
    runtime = _runtime()

    for index, choice in enumerate(program, start=1):
        runtime.apply_proposal(
            Proposal(proposal_id=f"p{index}", operations=_operations_for(runtime, choice))
        )

    ids = [entry.id for node in _walk(runtime.root) for entry in node.entries.values()]
    assert len(ids) == len(set(ids))
