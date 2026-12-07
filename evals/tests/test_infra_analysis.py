"""Guarantee: the analysis leaves the infrastructure errors out and says so.

Guarantees guarded here:
- the success and the stale use of a condition are computed over the trials that
  measured the agent;
- the rate of the infrastructure errors is reported beside every table.
"""

from __future__ import annotations

from typing import Any

from analysis.report import report
from analysis.stage_report import condition_table as stage_condition_table
from analysis.stage_report import stage_report


def _rows() -> list[dict[str, Any]]:
    """Two trials of one condition: one that answered, one the provider cut."""
    answered = {
        "instance": "one",
        "template": "trip_budget",
        "kind": "A",
        "condition": "n",
        "trial": 1,
        "success": 1,
        "stale_use": 0,
        "over_invalidation": 0,
        "partial": 1.0,
        "calls": 3,
        "total": 100,
        "tool_calls": 1,
        "refused": 0,
        "wall_time": 1.0,
        "submitted": 1,
        "outcome": "success",
    }
    cut = {
        **answered,
        "instance": "two",
        "success": 0,
        "stale_use": 0,
        "partial": 0.0,
        "calls": 9,
        "total": 0,
        "wall_time": 900.0,
        "submitted": 0,
        "outcome": "infrastructure_error",
    }
    return [answered, cut]


def test_the_condition_table_leaves_the_infrastructure_errors_out() -> None:
    table = stage_condition_table(_rows())

    assert "| n | 1 | 100.0% |" in table
    assert "| n | 2 |" not in table


def test_the_condition_table_says_how_many_were_infrastructure_errors() -> None:
    table = stage_condition_table(_rows())

    assert "| 1 |" in table


def test_the_report_says_how_many_trials_were_infrastructure_errors() -> None:
    text = report(_rows())

    assert "1 of 2 trial(s) were infrastructure errors (50.0%)" in text


def test_the_stage_report_says_it_too() -> None:
    text = stage_report(_rows(), "Stage 1")

    assert "1 of 2 trial(s) were infrastructure errors (50.0%)" in text


def test_a_run_without_infrastructure_errors_says_nothing() -> None:
    rows = [row for row in _rows() if row["outcome"] != "infrastructure_error"]

    assert "trial(s) were infrastructure errors" not in report(rows)
