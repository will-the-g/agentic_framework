"""Guarantee: a rejected proposal leaves the live state and the event log untouched.

The node a proposal returns, and the node the runtime hands out, are copies, so the
caller cannot change the state behind the runtime's back.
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
    before = runtime.node.model_dump(mode="json")
    before_events = len(runtime.node.events)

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
    assert runtime.node.model_dump(mode="json") == before
    assert len(runtime.node.events) == before_events


def test_policy_denial_changes_neither_state_nor_log(seeded_node, clock) -> None:
    def deny(_proposal: Proposal, _node) -> PolicyDecision:
        return PolicyDecision(decision="deny", reason="not allowed")

    runtime = Runtime(seeded_node, clock=clock, policy=deny)
    before = runtime.node.model_dump(mode="json")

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
    assert runtime.node.model_dump(mode="json") == before
    assert runtime.node.events == []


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
    assert len(runtime.node.events) == 1
    assert runtime.node.version == 1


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

    assert len(runtime.node.entries) == 4
    assert runtime.node.version == 1
    assert len(runtime.node.events) == 1


def test_changing_the_node_the_runtime_hands_out_changes_nothing(runtime: Runtime) -> None:
    """The node the runtime hands out is a copy, so a caller cannot change the state."""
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
    stored = runtime.node.version_index[runtime.node.version]

    handed_out = runtime.node
    handed_out.entries.clear()
    handed_out.version = 99

    assert runtime.node.version == 1
    assert runtime.node.version_index[1] == stored
    assert len(runtime.node.entries) == 4

    result = runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={"kind": "goal", "fields": {"description": "H", "priority": "low"}},
                )
            ],
        )
    )

    assert result.version == 2
    assert len(result.entries) == 5
    assert runtime.node.version_index[1] == stored
