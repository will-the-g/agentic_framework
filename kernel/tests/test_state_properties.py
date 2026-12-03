"""Guarantee: the node survives any program of proposals, valid and invalid.

The program is a list of choices; each choice becomes a proposal that is built
against the state as it stands, so the program is always applicable. Some choices
are bad on purpose: the kernel refuses them, and the state must not move.

Guarantees guarded here:
- a refused proposal leaves the whole node unchanged;
- replay at every version equals the live state at that version;
- the log of the node verifies against the state it rebuilds;
- the ids of the entries never collide;
- a saved node loads back equal to the node that was saved.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import FakeClock, build_seeded_node
from statekernel import (
    Entry,
    Node,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    load_node,
    replay,
    save_node,
    verify,
)

CHOICES = (
    "add_goal",
    "add_fact",
    "add_task",
    "update_fact",
    "update_goal",
    "retract",
    "confirm",
    "link",
    "tool",
    "unknown_id",
    "unknown_parameter",
    "unknown_alias",
)

PROGRAMS = st.lists(st.sampled_from(CHOICES), min_size=1, max_size=8)


def _valid_entries(node: Node, kind: str) -> list[Entry]:
    """The entries of one kind that the kernel would let an operation name."""
    return [
        entry
        for entry in node.entries.values()
        if entry.kind == kind and entry.validity == "valid"
    ]


def _add_fact(value: str) -> Operation:
    """An operation that adds a fact."""
    return Operation(
        type="add_entry",
        parameters={
            "kind": "fact",
            "fields": {"type": "t", "value": value, "source": "model"},
        },
    )


def _proposal_for(runtime: Runtime, choice: str, index: int) -> Proposal:
    """A proposal for the choice, built against the state as it stands."""
    node = runtime.node
    goals = _valid_entries(node, "goal")
    facts = _valid_entries(node, "fact")
    if choice == "add_goal":
        return _proposal(index, _add_goal())
    if choice == "add_fact":
        return _proposal(index, _add_fact(f"v{index}"))
    if choice == "add_task" and goals:
        return _proposal(
            index,
            Operation(
                type="add_entry",
                parameters={
                    "kind": "task",
                    "fields": {
                        "goal_id": goals[0].id,
                        "description": f"T{index}",
                        "assigned_to": "planner",
                    },
                },
            ),
        )
    if choice == "update_fact" and facts:
        return _proposal(
            index,
            Operation(
                type="update_entry",
                parameters={"id": facts[0].id, "fields": {"value": f"v{index}"}},
            ),
        )
    if choice == "update_goal" and goals:
        return _proposal(
            index,
            Operation(
                type="update_entry",
                parameters={"id": goals[0].id, "fields": {"priority": "medium"}},
            ),
        )
    if choice == "retract" and facts:
        return _proposal(
            index,
            Operation(type="retract_entry", parameters={"id": facts[0].id, "reason": "no"}),
        )
    if choice == "confirm":
        stale = [entry for entry in node.entries.values() if entry.stale]
        if stale:
            return _proposal(index, Operation(type="confirm_entry", parameters={"id": stale[0].id}))
    if choice == "link" and len(facts) > 1:
        return _proposal(
            index,
            Operation(type="link", parameters={"id": facts[0].id, "depends_on": [facts[1].id]}),
        )
    if choice == "tool":
        return _proposal(
            index,
            Operation(
                type="record_tool_request",
                parameters={"tool_name": "tool", "parameters": {}},
            ),
        )
    if choice == "unknown_parameter":
        return _proposal(
            index,
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {"type": "t", "value": "v", "source": "model"},
                    "surprise": 1,
                },
            ),
        )
    if choice == "unknown_alias":
        return _proposal(
            index,
            Operation(
                type="update_entry",
                parameters={"id": {"ref": "nope"}, "fields": {"value": "v"}},
            ),
        )
    return _proposal(
        index,
        Operation(type="update_entry", parameters={"id": 9999, "fields": {"value": "v"}}),
    )


def _add_goal() -> Operation:
    """An operation that adds a goal."""
    return Operation(
        type="add_entry",
        parameters={
            "kind": "goal",
            "fields": {"description": "G", "priority": "high"},
        },
    )


def _proposal(index: int, *operations: Operation) -> Proposal:
    """A proposal against the node, from the host."""
    return Proposal(proposal_id=f"p{index}", operations=list(operations))


@settings(max_examples=200, deadline=None)
@given(program=PROGRAMS)
def test_the_node_survives_any_program(program: list[str]) -> None:
    runtime = Runtime(build_seeded_node(), clock=FakeClock())
    snapshots: dict[int, dict] = {0: runtime.node.model_dump(mode="json")}

    for index, choice in enumerate(program, start=1):
        before = runtime.node.model_dump(mode="json")
        try:
            runtime.apply_proposal(_proposal_for(runtime, choice, index))
        except Rejection:
            assert runtime.node.model_dump(mode="json") == before
            continue
        snapshots[runtime.node.version] = runtime.node.model_dump(mode="json")

    live = runtime.node
    for version, expected in snapshots.items():
        assert replay(live, version).model_dump(mode="json") == expected
    assert verify(live) == []
    ids = [entry.id for entry in live.entries.values()]
    assert len(ids) == len(set(ids))
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "node.json"
        save_node(live, target)
        assert load_node(target).model_dump(mode="json") == live.model_dump(mode="json")
