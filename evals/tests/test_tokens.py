"""Guarantee: the token columns of a row add up, and nothing is counted twice.

Guarantees guarded here:
- the input, the cached input, the output and the reasoning are separate columns;
- the total is their sum;
- the tokens read from the cache are counted once, not twice.

The log is made by hand, so the numbers are pinned whatever a provider reports.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from analysis.exporter import rows_from_log


def _usage(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(**values)


def _sample(usage: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        id="trip_budget-A-k-abc",
        epoch=1,
        metadata={"template": "trip_budget", "kind": "A", "condition": "k"},
        store={"turns": 4, "calls": 4, "flags": []},
        scores={"grader": SimpleNamespace(value={"success": 1})},
        output=SimpleNamespace(usage=usage, completion="answer"),
        events=[],
        total_time=1.5,
    )


def _log(sample: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        samples=[sample],
        eval=SimpleNamespace(model="mockllm/scripted", task="state-kernel-k"),
    )


def test_the_columns_are_separate_and_the_total_is_their_sum() -> None:
    sample = _sample(
        _usage(
            input_tokens=1,
            input_tokens_cache_read=1200,
            input_tokens_cache_write=0,
            output_tokens=300,
            reasoning_tokens=120,
        )
    )

    row = rows_from_log(_log(sample))[0]

    assert row["input"] == 1
    assert row["cached_input"] == 1200
    assert row["output"] == 300
    assert row["reasoning"] == 120
    assert row["total"] == 1 + 1200 + 300 + 120


def test_the_billed_tokens_are_the_prompt_and_the_completion() -> None:
    """The reasoning is inside the completion, so it is not billed twice."""
    sample = _sample(
        _usage(
            input_tokens=1,
            input_tokens_cache_read=1200,
            input_tokens_cache_write=0,
            output_tokens=300,
            reasoning_tokens=120,
        )
    )

    row = rows_from_log(_log(sample))[0]

    assert row["billed"] == 1 + 1200 + 300


def test_the_cached_tokens_are_counted_once() -> None:
    sample = _sample(
        _usage(
            input_tokens=7,
            input_tokens_cache_read=900,
            input_tokens_cache_write=13,
            output_tokens=20,
            reasoning_tokens=5,
        )
    )

    row = rows_from_log(_log(sample))[0]

    assert row["cached_input"] == 913
    assert row["total"] == 7 + 913 + 20 + 5


def test_a_trial_without_usage_has_no_tokens() -> None:
    sample = _sample(_usage())

    row = rows_from_log(_log(sample))[0]

    assert row["input"] == 0
    assert row["cached_input"] == 0
    assert row["output"] == 0
    assert row["reasoning"] == 0
    assert row["total"] == 0
