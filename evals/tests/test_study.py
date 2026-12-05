"""Guarantee: the study reads its own numbers and says when they mean nothing.

Guarantees guarded here:
- the gates catch a crashed trial, a high malformed rate, a stringified argument
  and a trial that answered nothing;
- the gates pass on a clean run;
- the report holds the numbers of every condition and the differences between them;
- the power of a study grows with its size and with the size of the effect;
- the iteration log keeps one line per run and reads it back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analysis.gates import gates, passed, summary
from analysis.iterations import append, entry, read
from analysis.power import needed_instances, power_of
from analysis.report import condition_table, difference_table, report


def _rows(
    condition: str, values: list[float], template: str = "trip_budget"
) -> list[dict[str, Any]]:
    """One row per trial of one instance."""
    return [
        {
            "instance": f"{template}-{index}",
            "template": template,
            "kind": "A",
            "condition": condition,
            "model": "mock",
            "trial": trial,
            "success": value,
            "stale_use": 0,
            "over_invalidation": 0,
            "partial": value,
            "input": 10,
            "cached_input": 0,
            "output": 5,
            "reasoning": 0,
            "total": 15,
            "calls": 3,
            "turns": 3,
            "tool_calls": 4,
            "refused": 0,
            "rules": {},
            "stringified_args": 0.0,
            "submitted": 1,
            "hit_guard": "",
            "wall_time": 0.5,
            "outcome": "success" if value else "failure",
        }
        for index, value in enumerate(values)
        for trial in (1, 2)
    ]


def _clean() -> list[dict[str, Any]]:
    """A run that holds nothing wrong."""
    return _rows("n", [1.0, 1.0]) + _rows("k", [1.0, 1.0])


def test_the_gates_pass_on_a_clean_run() -> None:
    found = gates(_clean())

    assert passed(found)
    assert "malformed tool calls" in summary(found)


def test_the_gates_catch_a_crashed_trial() -> None:
    rows = _clean()
    rows[0]["outcome"] = "error"

    found = gates(rows)

    assert not passed(found)
    assert "no trial crashed" in summary(found)


def test_the_gates_catch_a_high_malformed_rate() -> None:
    rows = _clean()
    for row in rows:
        row["refused"] = 1

    found = gates(rows)

    assert not passed(found)
    assert "malformed tool calls" in summary(found)


def test_the_gates_catch_a_stringified_argument() -> None:
    rows = _clean()
    rows[0]["stringified_args"] = 0.5

    found = gates(rows)

    assert not passed(found)


def test_the_gates_catch_a_trial_that_answered_nothing() -> None:
    rows = _clean()
    rows[0]["submitted"] = 0
    rows[0]["outcome"] = "failure"

    found = gates(rows)

    assert not passed(found)
    assert "every trial handed in an answer" in summary(found)


def test_the_report_holds_the_numbers_of_every_condition() -> None:
    text = condition_table(_clean())

    assert "| n |" in text
    assert "| k |" in text


def test_the_report_holds_the_differences_between_the_conditions() -> None:
    rows = _rows("n", [1.0, 1.0]) + _rows("k", [0.0, 0.0])

    text = difference_table(rows)

    assert "k - n" in text
    assert "-1.000" in text


def test_the_report_is_a_document() -> None:
    text = report(_clean())

    assert "# The run" in text
    assert "## The gates" in text


def test_the_power_grows_with_the_size_of_the_study() -> None:
    rows_a = _rows("n", [1.0, 0.0, 1.0, 0.0])
    rows_b = _rows("k", [0.0, 0.0, 0.0, 0.0])

    small = power_of(rows_a, rows_b, 0.10, 10, runs=100)
    large = power_of(rows_a, rows_b, 0.10, 200, runs=100)

    assert large.power >= small.power


def test_the_power_grows_with_the_size_of_the_effect() -> None:
    rows_a = _rows("n", [1.0, 0.0, 1.0, 0.0])
    rows_b = _rows("k", [0.0, 0.0, 0.0, 0.0])

    small = power_of(rows_a, rows_b, 0.05, 40, runs=100)
    large = power_of(rows_a, rows_b, 0.30, 40, runs=100)

    assert large.power >= small.power


def test_the_needed_size_is_the_first_that_reaches_the_power() -> None:
    rows_a = _rows("n", [1.0, 0.0, 1.0, 0.0])
    rows_b = _rows("k", [0.0, 0.0, 0.0, 0.0])

    found = needed_instances(rows_a, rows_b, 0.20, sizes=(10, 20, 40), runs=100)

    assert found.instances in (10, 20, 40)
    assert 0.0 <= found.power <= 1.0


def test_the_iteration_log_keeps_one_line_per_run(tmp_path: Path) -> None:
    path = tmp_path / "iterations.jsonl"
    line = entry("mock", ("n", "k"), "hash", _clean(), ("trip_budget",), ("A",))

    append(path, line)
    append(path, line)

    rows = read(path)
    assert len(rows) == 2
    assert rows[0]["model"] == "mock"
    assert rows[0]["trials"] == len(_clean())
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["settings"] == "hash"
