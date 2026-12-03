"""Guarantee: a model can confirm a stale entry without rewriting it.

Guarantees guarded here:
- confirming clears the stale flag and changes nothing else: same content, no new
  entry, one more version, one more event, and replay still equals the live state;
- confirming an entry that is not stale is refused with `not_stale`;
- a superseded, retracted or unknown target hits the rule that fits it;
- a confirmed entry goes stale again when a dependency changes later;
- a confirm inside a proposal that fails later is rolled back with the proposal;
- an alias names the entry to confirm.
"""

from __future__ import annotations

import pytest

from statekernel import Entry, Node, Operation, Proposal, Rejection, Runtime, replay, state_hash


def _entries(node: Node) -> dict[int, Entry]:
    return {entry_id: entry.model_copy(deep=True) for entry_id, entry in node.entries.items()}


def _make_stale(runtime: Runtime) -> None:
    """Make the seeded task depend on the seeded fact, then supersede the fact."""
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
    assert runtime.node.entries[3].stale is True


def test_confirming_clears_the_stale_flag_and_changes_nothing_else(runtime: Runtime) -> None:
    _make_stale(runtime)
    before = _entries(runtime.node)
    version = runtime.node.version
    events = len(runtime.node.events)

    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[Operation(type="confirm_entry", parameters={"id": 3})],
        )
    )

    confirmed = runtime.node.entries[3]
    assert confirmed.stale is False
    assert confirmed.fields == before[3].fields
    assert confirmed.depends_on == before[3].depends_on
    assert confirmed.validity == before[3].validity
    assert set(runtime.node.entries) == set(before)
    assert runtime.node.version == version + 1
    assert len(runtime.node.events) == events + 1
    assert runtime.node.events[-1].type == "confirm_entry"
    assert runtime.node.events[-1].author == runtime.node.events[-1].author


def test_replay_at_every_version_equals_the_live_state(runtime: Runtime) -> None:
    snapshots = {runtime.node.version: _entries(runtime.node)}
    _make_stale(runtime)
    snapshots[runtime.node.version] = _entries(runtime.node)
    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[Operation(type="confirm_entry", parameters={"id": 3})],
        )
    )
    snapshots[runtime.node.version] = _entries(runtime.node)

    live = runtime.node
    for version, expected in snapshots.items():
        rebuilt = replay(live, version)
        assert rebuilt.entries == expected
        assert state_hash(rebuilt) == live.version_index[version]


def test_confirming_an_entry_that_is_not_stale_is_refused(runtime: Runtime) -> None:
    before = runtime.node.model_dump(mode="json")

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[Operation(type="confirm_entry", parameters={"id": 3})],
            )
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == "not_stale"
    assert "not stale" in error.value.message
    assert runtime.node.model_dump(mode="json") == before


def _supersede_the_fact(runtime: Runtime) -> None:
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


def _retract_the_task(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(type="retract_entry", parameters={"id": 3, "reason": "not needed"})
            ],
        )
    )


@pytest.mark.parametrize(
    ("setup", "target", "rule"),
    [
        pytest.param(_supersede_the_fact, 2, "not_valid", id="superseded"),
        pytest.param(_retract_the_task, 3, "not_valid", id="retracted"),
    ],
)
def test_confirming_an_invalid_entry_is_refused(
    runtime: Runtime, setup, target: int, rule: str
) -> None:
    setup(runtime)
    before = runtime.node.model_dump(mode="json")

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p2",
                operations=[Operation(type="confirm_entry", parameters={"id": target})],
            )
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == rule
    assert runtime.node.model_dump(mode="json") == before


def test_confirming_an_unknown_entry_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[Operation(type="confirm_entry", parameters={"id": 404})],
            )
        )

    assert error.value.stage == "references"
    assert error.value.rule == "unknown_entry"


def test_a_confirmed_entry_goes_stale_again_when_a_dependency_changes(
    runtime: Runtime,
) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(type="link", parameters={"id": 3, "depends_on": [2]}),
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "second", "value": "v", "source": "model"},
                        "ref": "second",
                    },
                ),
                Operation(type="link", parameters={"id": 3, "depends_on": [{"ref": "second"}]}),
            ],
        )
    )
    second = next(
        entry for entry in runtime.node.entries.values() if entry.fields.get("type") == "second"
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
    assert runtime.node.entries[3].stale is True

    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[Operation(type="confirm_entry", parameters={"id": 3})],
        )
    )
    assert runtime.node.entries[3].stale is False

    runtime.apply_proposal(
        Proposal(
            proposal_id="p4",
            operations=[
                Operation(type="retract_entry", parameters={"id": second.id, "reason": "gone"})
            ],
        )
    )
    assert runtime.node.entries[3].stale is True


def test_a_confirm_in_a_proposal_that_fails_later_is_rolled_back(runtime: Runtime) -> None:
    _make_stale(runtime)
    before = runtime.node.model_dump(mode="json")

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p3",
                operations=[
                    Operation(type="confirm_entry", parameters={"id": 3}),
                    Operation(
                        type="update_entry",
                        parameters={"id": 404, "fields": {"description": "nope"}},
                    ),
                ],
            )
        )

    assert error.value.stage == "references"
    assert runtime.node.model_dump(mode="json") == before
    assert runtime.node.entries[3].stale is True


def test_an_alias_names_the_entry_to_confirm(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "task",
                        "fields": {
                            "goal_id": 1,
                            "description": "Watch the market",
                            "assigned_to": "planner",
                        },
                        "depends_on": [2],
                        "ref": "watch",
                    },
                ),
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "a newer value"}}
                ),
                Operation(type="confirm_entry", parameters={"id": {"ref": "watch"}}),
            ],
        )
    )

    task = next(
        entry
        for entry in runtime.node.entries.values()
        if entry.fields.get("description") == "Watch the market"
    )
    assert task.stale is False
