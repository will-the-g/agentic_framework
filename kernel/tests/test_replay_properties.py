"""Guarantee: replay reproduces the live state and ids stay unique, for any sequence.

The generated program is a list of choices; each choice is turned into a proposal
that is valid against the state at that moment, so the sequence is always applicable.
References inside one proposal use aliases, never predicted ids, and the programs
delegate to children, work in them, deliver results and close delegations.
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
    "delegate",
    "child_work",
    "deliver",
    "adopt_item",
    "close_delegation",
    "tool_call",
)

PROGRAMS = st.lists(st.sampled_from(CHOICES), min_size=1, max_size=10)


def _valid_entries(root: Node, kind: str) -> list[Entry]:
    return [
        entry
        for entry in root.entries.values()
        if entry.kind == kind and entry.validity == "valid"
    ]


def _pending_child(runtime: Runtime) -> str | None:
    """A child whose delegation is still pending."""
    for child_id in sorted(runtime.root.substates):
        delegation = _delegation_for(runtime.root, child_id)
        if delegation is not None and delegation.fields.get("status") == "pending":
            return child_id
    return None


def _delegation_for(root: Node, child_id: str) -> Entry | None:
    """The delegation entry the parent holds for a child."""
    return next(
        (
            entry
            for entry in root.entries.values()
            if entry.kind == "delegation" and entry.fields.get("child_id") == child_id
        ),
        None,
    )


def _child_items(runtime: Runtime, child_id: str) -> list[int]:
    """The entries a child produced itself."""
    return [
        entry.id
        for entry in runtime.root.substates[child_id].entries.values()
        if entry.validity == "valid" and entry.seeded_from is None
    ]


def _proposal_for(runtime: Runtime, choice: str, index: int) -> Proposal:
    """A proposal that is valid against the state as it stands."""
    root = runtime.root
    goals = _valid_entries(root, "goal")
    facts = _valid_entries(root, "fact")
    tasks = _valid_entries(root, "task")
    if choice == "add_goal":
        return _proposal(index, _add_goal("G"))
    if choice == "add_goal_and_task":
        return _proposal(
            index,
            _add_goal("G2", ref="g"),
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
        )
    if choice == "add_fact":
        return _proposal(index, _add_fact())
    if choice == "add_fact_and_link":
        valid_ids = [eid for eid in sorted(root.entries) if root.entries[eid].validity == "valid"]
        if valid_ids:
            return _proposal(
                index,
                _add_fact(ref="f"),
                Operation(
                    type="link",
                    parameters={"id": valid_ids[0], "depends_on": [{"ref": "f"}]},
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
    if choice == "update_fact" and facts:
        return _proposal(
            index,
            Operation(
                type="update_entry",
                parameters={"id": facts[0].id, "fields": {"value": "v2"}},
            ),
        )
    if choice == "retract_task" and tasks:
        return _proposal(
            index, Operation(type="retract_entry", parameters={"id": tasks[0].id, "reason": "no"})
        )
    if choice == "confirm":
        stale = [entry for entry in root.entries.values() if entry.stale]
        if stale:
            return _proposal(index, Operation(type="confirm_entry", parameters={"id": stale[0].id}))
    if choice == "delegate":
        return _proposal(
            index,
            Operation(
                type="delegate",
                parameters={"child_id": f"child_{index}", "brief": "work"},
            ),
        )
    if choice == "child_work":
        child_id = _pending_child(runtime)
        if child_id is not None:
            return Proposal(
                proposal_id=f"p{index}",
                target_partition_id=child_id,
                source_partition_id=child_id,
                operations=[_add_fact()],
            )
    if choice == "deliver":
        child_id = _pending_child(runtime)
        if child_id is not None:
            return Proposal(
                proposal_id=f"p{index}",
                target_partition_id=child_id,
                source_partition_id=child_id,
                operations=[
                    Operation(
                        type="submit_result",
                        parameters={
                            "summary": "done",
                            "items": _child_items(runtime, child_id),
                            "status": "completed",
                        },
                    )
                ],
            )
    if choice == "adopt_item":
        for result in root.entries.values():
            if result.kind != "result":
                continue
            items = result.fields.get("items", [])
            adopted = result.fields.get("adopted", [])
            for item_index, _item in enumerate(items):
                if item_index in adopted:
                    continue
                return _proposal(
                    index,
                    Operation(
                        type="adopt_item",
                        parameters={
                            "result_id": result.id,
                            "item": item_index,
                            "accept_conflict": True,
                        },
                    ),
                )
    if choice == "close_delegation":
        child_id = _pending_child(runtime)
        if child_id is not None:
            delegation = _delegation_for(root, child_id)
            if delegation is not None:
                return _proposal(
                    index,
                    Operation(
                        type="close_delegation",
                        parameters={"id": delegation.id, "status": "cancelled"},
                    ),
                )
    return _proposal(
        index,
        Operation(
            type="record_tool_request",
            parameters={"tool_name": "tool", "parameters": {}},
        ),
    )


def _add_goal(description: str, ref: str | None = None) -> Operation:
    params: dict = {
        "kind": "goal",
        "fields": {"description": description, "priority": "high"},
    }
    if ref is not None:
        params["ref"] = ref
    return Operation(type="add_entry", parameters=params)


def _add_fact(ref: str | None = None) -> Operation:
    params: dict = {
        "kind": "fact",
        "fields": {"type": "t", "value": "v", "source": "model"},
    }
    if ref is not None:
        params["ref"] = ref
    return Operation(type="add_entry", parameters=params)


def _proposal(index: int, *operations: Operation) -> Proposal:
    """A proposal against the root, from the host."""
    return Proposal(proposal_id=f"p{index}", operations=list(operations))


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


def _run(runtime: Runtime, program: list[str]) -> None:
    for index, choice in enumerate(program, start=1):
        runtime.apply_proposal(_proposal_for(runtime, choice, index))


@settings(max_examples=200, deadline=None)
@given(program=PROGRAMS)
def test_replay_reproduces_the_live_state_for_any_program(program: list[str]) -> None:
    runtime = _runtime()
    snapshots = {0: _entries(runtime.root)}

    for index, choice in enumerate(program, start=1):
        runtime.apply_proposal(_proposal_for(runtime, choice, index))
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
    _run(runtime, program)

    ids = [entry.id for node in _walk(runtime.root) for entry in node.entries.values()]
    assert len(ids) == len(set(ids))


@settings(max_examples=200, deadline=None)
@given(program=PROGRAMS)
def test_no_event_log_mentions_an_alias(program: list[str]) -> None:
    runtime = _runtime()
    _run(runtime, program)

    for node in _walk(runtime.root):
        for event in node.events:
            assert "ref" not in event.operation.get("parameters", {})
