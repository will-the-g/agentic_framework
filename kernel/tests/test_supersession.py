"""Guarantee: updating a fact supersedes the old entry and makes its dependents stale.

The staleness follows the supersession chain: an entry that depends on a fact stays
watching it however many times the fact is superseded.
"""

from __future__ import annotations

import pytest

from statekernel import (
    Entry,
    Node,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    build_view,
    render,
    replay,
    state_hash,
)


def _entries(node: Node) -> dict[int, Entry]:
    return {entry_id: entry.model_copy(deep=True) for entry_id, entry in node.entries.items()}


def _successor(runtime: Runtime, entry_id: int) -> Entry:
    """The entry that superseded the given one."""
    return next(entry for entry in runtime.root.entries.values() if entry.supersedes == entry_id)


def _dependent(runtime: Runtime) -> Entry:
    """The fact that depends on the seeded fact."""
    return next(
        entry
        for entry in runtime.root.entries.values()
        if entry.fields.get("type") == "dependent"
    )


def test_updating_a_fact_supersedes_it_and_marks_dependents_stale(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(type="link", parameters={"id": 3, "depends_on": [2]}),
            ],
        )
    )
    assert runtime.root.entries[3].depends_on == [2]
    assert runtime.root.entries[3].stale is False

    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "a newer value"}}
                )
            ],
        )
    )

    old_fact = runtime.root.entries[2]
    assert old_fact.validity == "superseded"

    new_facts = [entry for entry in runtime.root.entries.values() if entry.supersedes == 2]
    assert len(new_facts) == 1
    assert new_facts[0].fields["value"] == "a newer value"

    assert runtime.root.entries[3].stale is True


def test_the_stale_flag_is_recorded_by_a_system_authored_event(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[Operation(type="link", parameters={"id": 3, "depends_on": [2]})],
        )
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "a newer value"}}
                )
            ],
        )
    )

    stale_events = [event for event in runtime.root.events if event.type == "mark_stale"]
    assert [event.author for event in stale_events] == ["system"]
    assert stale_events[0].operation["parameters"]["id"] == 3


def test_retracting_an_entry_makes_its_dependents_stale(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[Operation(type="link", parameters={"id": 3, "depends_on": [1]})],
        )
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(type="retract_entry", parameters={"id": 1, "reason": "no longer wanted"})
            ],
        )
    )

    assert runtime.root.entries[1].validity == "retracted"
    assert runtime.root.entries[3].stale is True


def _build_dependent(runtime: Runtime) -> None:
    """Add a fact that depends on the seeded fact."""
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "dependent", "value": "v", "source": "model"},
                        "depends_on": [2],
                    },
                )
            ],
        )
    )


def _supersede_the_fact(runtime: Runtime) -> None:
    """Supersede the seeded fact, so its dependent goes stale."""
    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "a newer value"}}
                )
            ],
        )
    )


def test_a_change_to_a_successor_stales_the_dependents_of_the_original(
    runtime: Runtime,
) -> None:
    """The dependent keeps watching the fact, however many times it is superseded."""
    _build_dependent(runtime)
    dependent = _dependent(runtime)
    _supersede_the_fact(runtime)
    successor = _successor(runtime, 2)
    assert runtime.root.entries[dependent.id].stale is True

    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[Operation(type="confirm_entry", parameters={"id": dependent.id})],
        )
    )
    assert runtime.root.entries[dependent.id].stale is False

    runtime.apply_proposal(
        Proposal(
            proposal_id="p4",
            operations=[
                Operation(
                    type="update_entry",
                    parameters={"id": successor.id, "fields": {"value": "newer still"}},
                )
            ],
        )
    )

    assert runtime.root.entries[dependent.id].stale is True
    prompt = render(build_view(runtime.root))
    assert "[stale: depends on ID 2 (superseded)]" in prompt


def test_retracting_the_successor_stales_the_dependents_of_the_original(
    runtime: Runtime,
) -> None:
    _build_dependent(runtime)
    dependent = _dependent(runtime)
    _supersede_the_fact(runtime)
    successor = _successor(runtime, 2)

    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[Operation(type="confirm_entry", parameters={"id": dependent.id})],
        )
    )
    assert runtime.root.entries[dependent.id].stale is False

    runtime.apply_proposal(
        Proposal(
            proposal_id="p4",
            operations=[
                Operation(type="retract_entry", parameters={"id": successor.id, "reason": "gone"})
            ],
        )
    )

    assert runtime.root.entries[dependent.id].stale is True


def test_an_already_stale_dependent_gets_no_second_mark_stale_event(
    runtime: Runtime,
) -> None:
    _build_dependent(runtime)
    dependent = _dependent(runtime)
    _supersede_the_fact(runtime)
    successor = _successor(runtime, 2)
    marked = [event for event in runtime.root.events if event.type == "mark_stale"]
    assert len(marked) == 1

    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[
                Operation(
                    type="update_entry",
                    parameters={"id": successor.id, "fields": {"value": "newer still"}},
                )
            ],
        )
    )

    marked = [event for event in runtime.root.events if event.type == "mark_stale"]
    assert len(marked) == 1
    assert runtime.root.entries[dependent.id].stale is True


def test_replay_at_every_version_equals_the_live_state(runtime: Runtime) -> None:
    snapshots = {runtime.root.version: _entries(runtime.root)}
    _build_dependent(runtime)
    snapshots[runtime.root.version] = _entries(runtime.root)
    _supersede_the_fact(runtime)
    snapshots[runtime.root.version] = _entries(runtime.root)
    successor = _successor(runtime, 2)
    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[
                Operation(
                    type="update_entry",
                    parameters={"id": successor.id, "fields": {"value": "newer still"}},
                )
            ],
        )
    )
    snapshots[runtime.root.version] = _entries(runtime.root)

    live = runtime.root
    for version, expected in snapshots.items():
        rebuilt = replay(live, version)
        assert rebuilt.entries == expected
        assert state_hash(rebuilt) == live.version_index[version]


def _stale_flags(node: Node) -> dict[int, bool]:
    """The stale flag of every entry, by id."""
    return {entry_id: entry.stale for entry_id, entry in node.entries.items()}


def test_replay_at_every_version_gives_the_same_stale_flags(runtime: Runtime) -> None:
    """Staleness is derived, so the replayed flags are the live ones."""
    snapshots: dict[int, dict[int, bool]] = {}
    _build_dependent(runtime)
    snapshots[runtime.root.version] = _stale_flags(runtime.root)
    _supersede_the_fact(runtime)
    snapshots[runtime.root.version] = _stale_flags(runtime.root)
    dependent = _dependent(runtime)
    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[Operation(type="confirm_entry", parameters={"id": dependent.id})],
        )
    )
    snapshots[runtime.root.version] = _stale_flags(runtime.root)
    successor = _successor(runtime, 2)
    runtime.apply_proposal(
        Proposal(
            proposal_id="p4",
            operations=[
                Operation(
                    type="update_entry",
                    parameters={"id": successor.id, "fields": {"value": "newer still"}},
                )
            ],
        )
    )
    snapshots[runtime.root.version] = _stale_flags(runtime.root)

    live = runtime.root
    for version, expected in snapshots.items():
        rebuilt = replay(live, version)
        assert _stale_flags(rebuilt) == expected


def _retract_the_fact(runtime: Runtime) -> None:
    """Retract the seeded fact, so it cannot be named any more."""
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1r",
            operations=[
                Operation(type="retract_entry", parameters={"id": 2, "reason": "gone"})
            ],
        )
    )


INVALID_TARGETS = [
    pytest.param(
        {"type": "update_entry", "parameters": {"id": 2, "fields": {"value": "x"}}},
        id="update_entry",
    ),
    pytest.param(
        {"type": "retract_entry", "parameters": {"id": 2, "reason": "no"}},
        id="retract_entry",
    ),
    pytest.param(
        {"type": "link", "parameters": {"id": 2, "depends_on": [1]}},
        id="link_id",
    ),
    pytest.param(
        {"type": "link", "parameters": {"id": 3, "depends_on": [2]}},
        id="link_depends_on",
    ),
    pytest.param(
        {
            "type": "add_entry",
            "parameters": {
                "kind": "fact",
                "fields": {"type": "t", "value": "v", "source": "model"},
                "depends_on": [2],
            },
        },
        id="add_depends_on",
    ),
    pytest.param(
        {"type": "confirm_entry", "parameters": {"id": 2}},
        id="confirm_entry",
    ),
]


@pytest.mark.parametrize("operation", INVALID_TARGETS)
@pytest.mark.parametrize(
    "make_invalid",
    [_supersede_the_fact, _retract_the_fact],
    ids=["superseded", "retracted"],
)
def test_an_operation_naming_an_invalid_entry_is_refused(
    runtime: Runtime, operation: dict, make_invalid
) -> None:
    make_invalid(runtime)
    before = runtime.root.model_dump(mode="json")

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(proposal_id="p2", operations=[Operation(**operation)])
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == "not_valid"
    assert runtime.root.model_dump(mode="json") == before


def test_a_task_may_not_name_a_retracted_goal(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[Operation(type="retract_entry", parameters={"id": 1, "reason": "gone"})],
        )
    )

    with pytest.raises(Rejection) as error:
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
                                "description": "T",
                                "assigned_to": "planner",
                            },
                        },
                    )
                ],
            )
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == "not_valid"


def test_the_refusal_names_the_current_version_through_a_chain(runtime: Runtime) -> None:
    """Fact 2 superseded twice: the refusal names the newest version of it."""
    _supersede_the_fact(runtime)
    first = _successor(runtime, 2)
    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": first.id, "fields": {"value": "newer"}}
                )
            ],
        )
    )
    current = _successor(runtime, first.id)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p3",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 2, "fields": {"value": "x"}}
                    )
                ],
            )
        )

    assert error.value.rule == "not_valid"
    assert f"its current version is entry {current.id}" in error.value.message
    assert error.value.expected is not None
    assert str(current.id) in error.value.expected


def test_the_refusal_of_a_retracted_entry_names_no_successor(runtime: Runtime) -> None:
    _retract_the_fact(runtime)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p2",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 2, "fields": {"value": "x"}}
                    )
                ],
            )
        )

    assert error.value.rule == "not_valid"
    assert "retracted" in error.value.message
    assert "current version" not in error.value.message
