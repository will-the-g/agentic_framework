"""Guarantee: a rejected proposal leaves the live state and the event log untouched.

The node a proposal returns is a copy, so the caller cannot change the state behind
the runtime's back.
"""

from __future__ import annotations

import pytest

from statekernel import Operation, PolicyDecision, Proposal, Rejection, Runtime


def test_rejected_proposal_changes_neither_state_nor_log(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p0",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "m", "value": 1, "source": "model"},
                    },
                )
            ],
        )
    )
    before = runtime.root.model_dump(mode="json")
    before_events = len(runtime.root.events)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 404, "fields": {"description": "x"}}
                    )
                ],
            )
        )

    assert error.value.stage == "references"
    assert runtime.root.model_dump(mode="json") == before
    assert len(runtime.root.events) == before_events


def test_policy_denial_changes_neither_state_nor_log(seeded_root, clock) -> None:
    def deny(_proposal: Proposal, _node) -> PolicyDecision:
        return PolicyDecision(decision="deny", reason="not allowed")

    runtime = Runtime(seeded_root, clock=clock, policy=deny)
    before = runtime.root.model_dump(mode="json")

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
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

    assert error.value.stage == "policy"
    assert runtime.root.model_dump(mode="json") == before
    assert runtime.root.events == []


def test_an_accepted_proposal_does_change_the_log(runtime: Runtime) -> None:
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
    assert len(runtime.root.events) == 1
    assert runtime.root.version == 1


def test_the_node_a_proposal_returns_is_a_copy(runtime: Runtime) -> None:
    """Changing the returned node leaves the runtime's state alone."""
    returned = runtime.apply_proposal(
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

    returned.entries.clear()
    returned.version = 99

    assert len(runtime.root.entries) == 4
    assert runtime.root.version == 1
    assert len(runtime.root.events) == 1
