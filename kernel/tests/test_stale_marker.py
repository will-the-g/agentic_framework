"""Guarantee: a stale entry stays in the prompt, marked with what changed.

Guarantees guarded here:
- a stale entry is rendered in its section, with a marker naming its changed
  dependencies;
- an entry that is not stale is rendered exactly as before;
- superseded and retracted entries stay hidden;
- updating a stale entry yields an entry that is not stale.
"""

from __future__ import annotations

from statekernel import Operation, Proposal, Runtime, build_view, render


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


def test_a_stale_entry_is_rendered_with_a_marker(runtime: Runtime) -> None:
    _make_stale(runtime)

    prompt = render(build_view(runtime.root))

    assert runtime.root.entries[3].stale is True
    assert (
        "Task (ID: 3, Goal ID: 1, assigned to planner, status: pending): Draft the brief "
        "[stale: depends on ID 2 (superseded)]" in prompt
    )


def test_the_marker_names_every_changed_dependency(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(type="link", parameters={"id": 3, "depends_on": [1, 2]}),
            ],
        )
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "a newer value"}}
                ),
                Operation(
                    type="retract_entry", parameters={"id": 1, "reason": "not needed"}
                ),
            ],
        )
    )

    prompt = render(build_view(runtime.root))

    assert "[stale: depends on ID 1 (retracted), ID 2 (superseded)]" in prompt


def test_an_entry_that_is_not_stale_is_rendered_unchanged(runtime: Runtime) -> None:
    prompt = render(build_view(runtime.root))

    assert (
        "Task (ID: 3, Goal ID: 1, assigned to planner, status: pending): Draft the brief" in prompt
    )
    assert "[stale" not in prompt


def test_superseded_and_retracted_entries_stay_hidden(runtime: Runtime) -> None:
    _make_stale(runtime)
    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[
                Operation(
                    type="retract_entry", parameters={"id": 1, "reason": "not needed"}
                )
            ],
        )
    )

    prompt = render(build_view(runtime.root))

    assert "Goal (ID: 1," not in prompt
    assert "Audience" not in prompt and "Small businesses" not in prompt


def test_updating_a_stale_entry_yields_an_entry_that_is_not_stale(runtime: Runtime) -> None:
    _make_stale(runtime)
    assert runtime.root.entries[3].stale is True

    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[
                Operation(
                    type="update_entry",
                    parameters={"id": 3, "fields": {"description": "Draft it again"}},
                )
            ],
        )
    )

    assert runtime.root.entries[3].stale is False
    prompt = render(build_view(runtime.root))
    assert "[stale" not in prompt
    assert "Draft it again" in prompt
