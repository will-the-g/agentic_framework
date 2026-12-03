"""Retry with a circuit breaker, for a host that talks to a model.

The kernel never calls a model. The host supplies the function that proposes, and
this module asks it again when the kernel refuses the proposal: the refusal, with
the feedback the profile wrote, goes back to the proposer, and the loop stops when
the refusals stop being informative or the attempts run out.

A refused proposal changes nothing, so the loop can try again without checking
the state in between.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .models import Node, Proposal, Rejection
from .runtime import Runtime

MAX_ATTEMPTS = 3
REPEATED_REJECTION = "repeated_rejection"
MAX_ATTEMPTS_REASON = "max_attempts"

Proposer = Callable[[Rejection | None], Proposal]


@dataclass(frozen=True)
class RetryPolicy:
    """How many proposals the host may have refused before it gives up."""

    max_attempts: int = MAX_ATTEMPTS


class GaveUp(Exception):
    """The host gave up: the refusals are in `rejections`, the reason in `reason`."""

    def __init__(self, rejections: list[Rejection], reason: str) -> None:
        super().__init__(reason)
        self.rejections = rejections
        self.reason = reason


def propose_with_retries(
    runtime: Runtime, propose: Proposer, policy: RetryPolicy = RetryPolicy()
) -> Node:
    """Apply the first proposal the kernel accepts, asking again after a refusal.

    The proposer is called with `None` the first time and with the last refusal
    every time after that, so it can read the feedback the profile wrote. The loop
    stops early when two refusals in a row say the same thing about the same
    operation, and otherwise after the policy's attempts.
    """
    rejections: list[Rejection] = []
    previous: Rejection | None = None
    for _attempt in range(policy.max_attempts):
        try:
            return runtime.apply_proposal(propose(previous))
        except Rejection as rejection:
            rejections.append(rejection)
            if previous is not None and _same_refusal(previous, rejection):
                raise GaveUp(rejections, REPEATED_REJECTION) from None
            previous = rejection
    raise GaveUp(rejections, MAX_ATTEMPTS_REASON)


def _same_refusal(first: Rejection, second: Rejection) -> bool:
    """True when two refusals name the same rule, operation and field."""
    return (first.rule, first.op_index, first.field) == (
        second.rule,
        second.op_index,
        second.field,
    )
