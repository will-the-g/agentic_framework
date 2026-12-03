"""Guarantee: a proposal built against an out-of-date view is refused.

The base version is the version the caller saw. If the entries the proposal
touches have moved on since then, the proposal is refused rather than applied to a
state the caller never saw.

Guarantees guarded here:
- a confirm built on an out-of-date view is refused, because a confirm touches the
  entry it confirms;
- a confirm built on the current view is accepted;
- a confirm is refused when a dependency of the confirmed entry moved on after the
  base version, because a confirm touches what the entry depends on;
- a base version ahead of the node is refused.
"""

from __future__ import annotations

import pytest

from statekernel import Operation, Proposal, Rejection, Runtime


def _link_the_task(runtime: Runtime) -> None:
    """Make the seeded task depend on the seeded fact."""
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[Operation(type="link", parameters={"id": 3, "depends_on": [2]})],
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


def _supersede_the_fact_again(runtime: Runtime) -> None:
    """Supersede the current version of the seeded fact."""
    current = next(
        entry.id
        for entry in runtime.root.entries.values()
        if entry.kind == "fact" and entry.validity == "valid"
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[
                Operation(
                    type="update_entry",
                    parameters={"id": current, "fields": {"value": "a newer value still"}},
                )
            ],
        )
    )


def test_a_confirm_built_on_an_out_of_date_view_is_refused(runtime: Runtime) -> None:
    _link_the_task(runtime)
    _supersede_the_fact(runtime)
    assert runtime.root.entries[3].stale is True

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p3",
                base_version=1,
                operations=[Operation(type="confirm_entry", parameters={"id": 3})],
            )
        )

    assert error.value.stage == "references"
    assert error.value.rule == "base_version_stale"


def test_a_confirm_built_on_the_current_view_is_accepted(runtime: Runtime) -> None:
    _link_the_task(runtime)
    _supersede_the_fact(runtime)

    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            base_version=runtime.root.version,
            operations=[Operation(type="confirm_entry", parameters={"id": 3})],
        )
    )

    assert runtime.root.entries[3].stale is False


def test_a_base_version_ahead_of_the_node_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                base_version=5,
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "goal",
                            "fields": {"description": "G", "priority": "low"},
                        },
                    )
                ],
            )
        )

    assert error.value.stage == "references"
    assert error.value.rule == "base_version_ahead"


def test_a_confirm_built_before_the_dependency_changed_again_is_refused(
    runtime: Runtime,
) -> None:
    """The dependency of the confirmed entry moved on after the base version."""
    _link_the_task(runtime)
    _supersede_the_fact(runtime)
    base = runtime.root.version
    _supersede_the_fact_again(runtime)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p4",
                base_version=base,
                operations=[Operation(type="confirm_entry", parameters={"id": 3})],
            )
        )

    assert error.value.stage == "references"
    assert error.value.rule == "base_version_stale"


def test_a_confirm_built_on_the_current_view_is_accepted_after_the_second_update(
    runtime: Runtime,
) -> None:
    _link_the_task(runtime)
    _supersede_the_fact(runtime)
    _supersede_the_fact_again(runtime)

    runtime.apply_proposal(
        Proposal(
            proposal_id="p4",
            base_version=runtime.root.version,
            operations=[Operation(type="confirm_entry", parameters={"id": 3})],
        )
    )

    assert runtime.root.entries[3].stale is False
