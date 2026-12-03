"""Guarantee: replaying a version the node does not have is refused, not answered with nothing."""

from __future__ import annotations

import pytest

from statekernel import Operation, Proposal, Rejection, Runtime, replay


def test_replay_of_an_unknown_version_is_rejected(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        replay(runtime.node, 999)
    assert error.value.rule == "unknown_version"
    assert error.value.stage == "replay"


def test_replay_of_a_version_that_was_never_applied_is_rejected(runtime: Runtime) -> None:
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

    with pytest.raises(Rejection) as error:
        replay(runtime.node, 2)
    assert error.value.rule == "unknown_version"
