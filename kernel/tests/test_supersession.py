"""Guarantee: updating a fact supersedes the old entry and makes its dependents stale."""

from __future__ import annotations

from statekernel import Operation, Proposal, Runtime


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


def test_derived_changes_can_be_switched_off(seeded_root, clock) -> None:
    runtime = Runtime(seeded_root, clock=clock, derive_stale=False)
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

    assert runtime.root.entries[3].stale is False
    assert runtime.root.entries[2].validity == "superseded"
