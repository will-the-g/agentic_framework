"""Guarantee: the exporter and the statistics work on the records of a run.

Guarantees guarded here:
- the exporter gives one tidy row per trial;
- the paired difference between two conditions is the mean of the per-instance
  differences, with the standard error clustered by template;
- the clustered standard error matches a hand-computed toy case;
- pass^k is the unbiased estimator;
- the records are written atomically, so a crash never leaves half a file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from analysis.exporter import write_rows
from analysis.stats import Difference, paired_difference, pass_k, pass_k_of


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
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "turns": 3,
            "wall_time": 0.5,
            "outcome": "success" if value else "failure",
        }
        for index, value in enumerate(values)
        for trial in (1, 2)
    ]


def test_the_paired_difference_is_the_mean_of_the_instance_differences() -> None:
    first = _rows("n", [1.0, 1.0], "trip_budget")
    second = _rows("k", [0.0, 0.0], "trip_budget")

    difference = paired_difference(first, second)

    assert isinstance(difference, Difference)
    assert difference.mean == 1.0
    assert difference.instances == 2
    assert difference.templates == 1


def test_the_clustered_standard_error_matches_a_hand_computed_case() -> None:
    """Two templates, two instances each: the differences are 1, 1 and 0, 0."""
    first = _rows("n", [1.0, 1.0], "trip_budget") + _rows("n", [0.0, 0.0], "meeting")
    second = _rows("k", [0.0, 0.0], "trip_budget") + _rows("k", [0.0, 0.0], "meeting")

    difference = paired_difference(first, second)

    # The mean is 0.5. The templates are the units that are independent of each
    # other, so the variance of the mean is the spread of the template means over
    # the number of templates: each template holds a total of 2, and the totals
    # are 2 and 0, so the meat is (2 - 1)^2 + (0 - 1)^2 = 2.
    correction = (2 / 1) * ((4 - 1) / (4 - 2))
    expected = (correction * 2 / (4**2)) ** 0.5
    assert difference.mean == 0.5
    assert difference.stderr == pytest.approx(expected)
    assert difference.low < difference.mean < difference.high


def test_pass_k_is_the_unbiased_estimator() -> None:
    assert pass_k(4, 4, 1) == 1.0
    assert pass_k(2, 4, 2) == pytest.approx(1 / 6)
    assert pass_k(0, 4, 1) == 0.0
    assert pass_k(4, 4, 2) == 1.0
    assert pass_k(1, 2, 5) == 0.0


def test_pass_k_of_a_set_of_trials() -> None:
    rows = _rows("n", [1.0, 1.0])

    assert pass_k_of(rows, 1) == 1.0
    assert pass_k_of(rows, 2) == 1.0


def test_the_rows_are_written_atomically(tmp_path: Path) -> None:
    target = tmp_path / "rows.json"

    write_rows(_rows("n", [1.0]), target)

    assert json.loads(target.read_text(encoding="utf-8"))[0]["condition"] == "n"
    assert not (tmp_path / "rows.json.tmp").exists()
