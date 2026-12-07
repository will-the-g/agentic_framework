"""The infrastructure errors: the trials the provider cut short, not the agent.

A trial that a runaway guard cuts because the endpoint stopped answering does not
measure the agent; it measures the provider. The rule is post-hoc and it reads the
log of the trial.

A model call is a stall when the trial ended with the call still waiting, when the
provider had sent nothing back at all, and when it had been waiting for longer
than the stall threshold. The provider wait of a trial is the time it spent
waiting on such calls, joined, so a trial with several calls waiting at once is
not counted twice.

A trial is an infrastructure error when a guard cut it and the provider was the
reason: either the trial ended with a stall waiting, or the provider wait is more
than the stall share of the wall time. Every other trial that a guard cut is an
agent failure: the agent ran out of tokens or out of turns.

The thresholds are settings, and they come from the run they describe. In stage 1
the longest call that answered took 228.7 seconds, so a call that is still waiting
after 240 seconds has not answered in a time at which any call of the run
answered: it is a stall. A trial that spent more than 60% of its wall time
waiting for the provider was not measuring the agent.

    python -m live_baseline --stage 1 --rerun-infra
"""

from __future__ import annotations

import os
from typing import Any, NamedTuple

STALL_SECONDS = 240.0
STALL_SHARE = 0.6
MAX_ATTEMPTS = 3

STALL_ENV = "STATEKERNEL_INFRA_STALL_SECONDS"
SHARE_ENV = "STATEKERNEL_INFRA_STALL_SHARE"
ATTEMPTS_ENV = "STATEKERNEL_INFRA_MAX_ATTEMPTS"

OUTCOME = "infrastructure_error"


class Call(NamedTuple):
    """One model call of a trial: when it started, when it ended, and what it sent."""

    start: float
    end: float
    answered: bool
    produced: bool

    @property
    def seconds(self) -> float:
        """How long the call took, or how long the trial waited for it."""
        return max(0.0, self.end - self.start)


def stall_seconds() -> float:
    """The latency above which a model call counts as a provider stall."""
    return _number(STALL_ENV, STALL_SECONDS)


def stall_share() -> float:
    """The share of the wall time that must be provider wait."""
    return _number(SHARE_ENV, STALL_SHARE)


def max_attempts() -> int:
    """How many times a trial may be run again after an infrastructure error."""
    return int(_number(ATTEMPTS_ENV, float(MAX_ATTEMPTS)))


def is_stall(call: Call, threshold: float) -> bool:
    """True when a call is a provider stall.

    A call that had not answered when the trial ended, that the provider had
    sent nothing back for, and that had been waiting for longer than the
    threshold. A call that answered slowly is not a stall: the model wrote a lot,
    and that is the agent's doing.
    """
    return not call.answered and not call.produced and call.seconds > threshold


def provider_wait(calls: list[Call], threshold: float) -> float:
    """The seconds the trial spent waiting on calls that did not answer.

    The intervals of the stalls are joined, so a trial that had several calls
    waiting at once is not counted more than once.
    """
    slow = sorted((call.start, call.end) for call in calls if is_stall(call, threshold))
    if not slow:
        return 0.0
    total = 0.0
    current_start, current_end = slow[0]
    for start, end in slow[1:]:
        if start > current_end:
            total += current_end - current_start
            current_start, current_end = start, end
            continue
        current_end = max(current_end, end)
    total += current_end - current_start
    return total


def is_infrastructure(
    cut_by_guard: bool, wall_time: float, wait: float, stalled: bool
) -> bool:
    """True when the trial was cut by the provider rather than by the agent."""
    if not cut_by_guard:
        return False
    if stalled:
        return True
    if wall_time <= 0:
        return False
    return wait / wall_time > stall_share()


def outcome_label(score: dict[str, Any], infrastructure: bool) -> str:
    """The label of a trial: the outcome of the agent, or the failure of the provider."""
    if infrastructure:
        return OUTCOME
    from scorers.grader import OVER_INVALIDATION, STALE_USE, SUCCESS

    if int(score.get(SUCCESS, 0)):
        return "success"
    if int(score.get(STALE_USE, 0)):
        return "stale_use"
    if int(score.get(OVER_INVALIDATION, 0)):
        return "over_invalidation"
    return "failure"


def latest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The last attempt of every trial of a run.

    A trial that was run again keeps its earlier attempt in the log, and the
    earlier attempt is not what the run measured.
    """
    last: dict[str, dict[str, Any]] = {}
    for row in rows:
        last[str(row.get("trial_id", ""))] = row
    return list(last.values())


def counted(rows: list[dict[str, Any]], condition: str = "") -> list[dict[str, Any]]:
    """The rows that measure the agent: the infrastructure errors are not among them.

    With a condition named, the rows of that condition.
    """
    kept = [row for row in rows if str(row.get("outcome", "")) != OUTCOME]
    if condition:
        kept = [row for row in kept if str(row.get("condition", "")) == condition]
    return kept


def failures(rows: list[dict[str, Any]], condition: str = "") -> int:
    """How many trials were infrastructure errors, of a condition when one is named."""
    own = [row for row in rows if str(row.get("outcome", "")) == OUTCOME]
    if condition:
        own = [row for row in own if str(row.get("condition", "")) == condition]
    return len(own)


def share(rows: list[dict[str, Any]]) -> float:
    """The share of the trials that were infrastructure errors."""
    if not rows:
        return 0.0
    failed = sum(1 for row in rows if str(row.get("outcome", "")) == OUTCOME)
    return failed / len(rows)


def note(rows: list[dict[str, Any]]) -> str:
    """The line that says how many trials were infrastructure errors."""
    total = len(rows)
    if not total:
        return ""
    failed = sum(1 for row in rows if str(row.get("outcome", "")) == OUTCOME)
    if not failed:
        return ""
    return (
        f"{failed} of {total} trial(s) were infrastructure errors "
        f"({failed / total:.1%}) and are not counted here."
    )


def _number(name: str, fallback: float) -> float:
    """The setting of a name, from the environment when it says one."""
    chosen = os.environ.get(name, "")
    if not chosen:
        return fallback
    try:
        return float(chosen)
    except ValueError:
        return fallback
