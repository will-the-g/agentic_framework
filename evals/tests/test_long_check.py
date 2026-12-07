"""Guarantee: the long check says whether the long track measured anything.

Guarantees guarded here:
- a run without a change is a failure, not a pass;
- the check says whether the old value was out of view when the change arrived,
  whether the summary of the condition C was called, and whether the change
  arrived late enough.
"""

from __future__ import annotations

from typing import Any

from analysis.long_check import checks, passed, report


def _row(**values: Any) -> dict[str, Any]:
    """A trial of the long track."""
    row = {
        "trial_id": "trip_budget-F-n-abcdef01",
        "condition": "n",
        "turns": 20,
        "long_track": 1,
        "long_first_use": 2,
        "long_event_turn": 12,
        "long_out_of_view": 8,
        "long_event_growth": 9000,
        "long_window_tokens": 5000,
        "summary_calls": 0,
        "outcome": "success",
    }
    row.update(values)
    return row


def test_a_run_that_measured_nothing_fails() -> None:
    rows = [_row(long_event_turn=0, long_out_of_view=0, long_event_growth=0)]

    assert not passed(rows)


def test_a_run_that_measured_something_passes() -> None:
    rows = [
        _row(),
        _row(condition="c", summary_calls=3),
    ]

    assert passed(rows)


def test_the_check_says_what_it_found() -> None:
    rows = [_row(long_event_turn=0)]

    text = report(rows)

    assert "the change arrived in every trial" in text
    assert "FAIL" in text
    assert "0 of 1 trial(s) saw the change" in text


def test_the_check_needs_a_long_track_trial() -> None:
    rows = [_row(long_track=0)]

    assert not passed(rows)
    assert checks(rows)[0][0] == "the long track ran"
