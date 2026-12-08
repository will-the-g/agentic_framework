"""The gate of the pilot: the rule is applied as it was written."""

from __future__ import annotations

from typing import Any

import pytest

from analysis.pilot_gate import (
    GO_LONG,
    GO_SHORT,
    INCONCLUSIVE,
    MIN_TRIALS,
    STOP,
    THRESHOLD,
    decide,
    track_of,
    verified,
)


def row(
    condition: str, stale: int = 0, success: int = 1, outcome: str = "failure"
) -> dict[str, Any]:
    """One trial of a pilot."""
    return {
        "condition": condition,
        "stale_use": stale,
        "success": success,
        "outcome": outcome,
    }


def baseline(trials: int, stale: int, solved: int | None = None) -> list[dict[str, Any]]:
    """The trials of the condition N of a track.

    The baseline solves half of its trials by default, so the tasks are neither
    broken nor saturated.
    """
    if solved is None:
        solved = trials // 2
    rows = []
    for index in range(trials):
        rows.append(
            row(
                "n",
                stale=1 if index < stale else 0,
                success=1 if index < solved else 0,
            )
        )
    return rows


def test_the_gate_goes_when_the_long_track_is_stale() -> None:
    """A baseline that goes stale on the long track sends the study on."""
    long = baseline(20, 5)
    short = baseline(20, 0)
    decision = decide(long, short)
    assert decision.outcome == GO_LONG
    assert decision.goes


def test_the_gate_stops_when_neither_track_is_stale() -> None:
    """A baseline that never goes stale stops the study."""
    long = baseline(20, 0)
    short = baseline(20, 1)
    decision = decide(long, short)
    assert decision.outcome == STOP
    assert not decision.goes


def test_the_gate_falls_back_to_the_short_track() -> None:
    """A short track that is stale sends the study on when the long track is not."""
    long = baseline(20, 0)
    short = baseline(20, 4)
    decision = decide(long, short)
    assert decision.outcome == GO_SHORT
    assert decision.goes


def test_the_gate_stops_when_the_long_track_cannot_be_read() -> None:
    """A long track with too few trials does not carry the decision on its own."""
    long = baseline(MIN_TRIALS - 1, 0)
    short = baseline(20, 0)
    decision = decide(long, short)
    assert decision.outcome == STOP
    assert "cannot be read" in decision.reason


def test_the_gate_goes_on_the_short_track_when_the_long_track_cannot_be_read() -> None:
    """A stale short track carries the decision when the long track is missing."""
    long = baseline(MIN_TRIALS - 1, 0)
    short = baseline(20, 4)
    decision = decide(long, short)
    assert decision.outcome == GO_SHORT


def test_the_gate_does_not_read_a_broken_short_track() -> None:
    """A short track N never solves is not a measurement of the tasks."""
    long = baseline(20, 0)
    short = baseline(20, 0, solved=0)
    decision = decide(long, short)
    assert decision.outcome == INCONCLUSIVE
    assert not decision.goes


def test_the_gate_does_not_read_a_saturated_short_track() -> None:
    """A short track N always solves does not measure the tasks either."""
    long = baseline(20, 0)
    short = baseline(20, 0, solved=20)
    decision = decide(long, short)
    assert decision.outcome == INCONCLUSIVE


def test_the_trials_the_provider_cut_are_left_out() -> None:
    """A trial the provider cut is not a trial of the baseline."""
    rows = baseline(20, 0) + [row("n", outcome="infrastructure_error") for _ in range(5)]
    track = track_of("short", rows)
    assert track.trials == 20
    assert track.stale == 0


def test_the_rate_is_the_share_of_the_answered_trials() -> None:
    """The rate is the share of the answered trials, not of all of them."""
    rows = [row("n", stale=1)] + [row("n") for _ in range(2)] + [row("k") for _ in range(7)]
    track = track_of("short", rows)
    assert track.trials == 3
    assert track.rate == pytest.approx(1 / 3)


def test_the_threshold_is_fifteen_per_cent() -> None:
    """The threshold of the gate is the one that was written down."""
    assert THRESHOLD == 0.15


def test_a_track_of_no_trials_is_not_measured() -> None:
    """A track without trials cannot be read."""
    track = track_of("long", [])
    assert not track.measured
    assert track.rate == 0.0


def test_the_rule_on_the_disk_is_the_rule_that_was_registered() -> None:
    """The rule was registered with its digest, and it has not changed since."""
    assert verified()
