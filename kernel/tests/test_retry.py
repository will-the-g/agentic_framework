"""Guarantee: a refusal can go back to the model and be tried again.

The kernel never calls a model: the host supplies the proposer, and the kernel
only says yes or no.

Guarantees guarded here:
- the first proposal the kernel accepts is the one that is applied;
- the proposer is called with the last refusal, feedback included;
- two refusals in a row that say the same thing stop the loop early;
- the loop stops after the policy's attempts;
- giving up changes neither the state nor the version.
"""

from __future__ import annotations

import pytest

from statekernel import (
    GaveUp,
    Operation,
    Proposal,
    Rejection,
    RetryPolicy,
    Runtime,
    propose_with_retries,
)


class ScriptedProposer:
    """A proposer that plays a fixed script of proposals."""

    def __init__(self, *proposals: Proposal) -> None:
        self._proposals = list(proposals)
        self.seen: list[Rejection | None] = []

    def __call__(self, rejection: Rejection | None) -> Proposal:
        self.seen.append(rejection)
        return self._proposals[len(self.seen) - 1]


def _good_proposal() -> Proposal:
    """A proposal the kernel accepts."""
    return Proposal(
        proposal_id="good",
        operations=[
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {"type": "t", "value": "v", "source": "model"},
                },
            )
        ],
    )


def _unknown_entry_proposal() -> Proposal:
    """A proposal the kernel refuses, because the entry does not exist."""
    return Proposal(
        proposal_id="bad",
        operations=[
            Operation(type="update_entry", parameters={"id": 404, "fields": {"value": "v"}})
        ],
    )


def _unknown_parameter_proposal() -> Proposal:
    """A proposal the kernel refuses, because it carries a parameter it does not take."""
    return Proposal(
        proposal_id="worse",
        operations=[
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {"type": "t", "value": "v", "source": "model"},
                    "surprise": 1,
                },
            )
        ],
    )


def test_the_first_accepted_proposal_is_applied(runtime: Runtime) -> None:
    proposer = ScriptedProposer(_good_proposal())

    node = propose_with_retries(runtime, proposer)

    assert node.version == 1
    assert len(node.entries) == 4
    assert proposer.seen == [None]


def test_a_fixed_proposal_is_applied_on_the_second_try(runtime: Runtime) -> None:
    proposer = ScriptedProposer(_unknown_entry_proposal(), _good_proposal())

    node = propose_with_retries(runtime, proposer)

    assert node.version == 1
    assert len(proposer.seen) == 2
    assert proposer.seen[1] is not None
    assert proposer.seen[1].rule == "unknown_entry"


def test_the_proposer_receives_the_feedback_of_the_last_refusal(runtime: Runtime) -> None:
    proposer = ScriptedProposer(_unknown_entry_proposal(), _good_proposal())

    propose_with_retries(runtime, proposer)

    refusal = proposer.seen[1]
    assert refusal is not None
    assert refusal.feedback is not None
    assert refusal.message in refusal.feedback


def test_two_identical_refusals_stop_the_loop_early(runtime: Runtime) -> None:
    proposer = ScriptedProposer(_unknown_entry_proposal(), _unknown_entry_proposal())

    with pytest.raises(GaveUp) as error:
        propose_with_retries(runtime, proposer, RetryPolicy(max_attempts=5))

    assert error.value.reason == "repeated_rejection"
    assert len(error.value.rejections) == 2
    assert len(proposer.seen) == 2


def test_the_loop_stops_after_the_policy_says_so(runtime: Runtime) -> None:
    proposer = ScriptedProposer(
        _unknown_entry_proposal(), _unknown_parameter_proposal(), _unknown_entry_proposal()
    )

    with pytest.raises(GaveUp) as error:
        propose_with_retries(runtime, proposer, RetryPolicy(max_attempts=3))

    assert error.value.reason == "max_attempts"
    assert len(error.value.rejections) == 3
    assert len(proposer.seen) == 3


def test_giving_up_changes_neither_state_nor_version(runtime: Runtime) -> None:
    before = runtime.node.model_dump(mode="json")
    proposer = ScriptedProposer(_unknown_entry_proposal(), _unknown_entry_proposal())

    with pytest.raises(GaveUp):
        propose_with_retries(runtime, proposer)

    assert runtime.node.model_dump(mode="json") == before
    assert runtime.node.version == 0
    assert runtime.node.events == []


def test_the_refusals_are_kept_in_the_order_they_came(runtime: Runtime) -> None:
    proposer = ScriptedProposer(_unknown_entry_proposal(), _unknown_parameter_proposal())

    with pytest.raises(GaveUp) as error:
        propose_with_retries(runtime, proposer, RetryPolicy(max_attempts=2))

    rules = [rejection.rule for rejection in error.value.rejections]
    assert rules == ["unknown_entry", "unknown_parameter"]
