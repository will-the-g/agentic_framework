"""Guarantee: the token columns of a row add up, and nothing is counted twice.

Guarantees guarded here:
- the input, the cached input, the output and the reasoning are separate columns;
- the total is the sum of the columns the provider counts;
- the tokens read from the cache are counted once, not twice;
- a provider that counts the reasoning inside the completion does not have it
  added on top, and a provider that counts it apart has it added.

The logs are made by hand, so the numbers are pinned whatever a provider
reports.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from analysis.exporter import rows_from_log

MINIMAX = "openai-api/minimax/MiniMax-M3.1-Flash"
GEMINI = "google/gemini-3-pro"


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


def _log(sample: SimpleNamespace, model: str = MINIMAX) -> SimpleNamespace:
    return SimpleNamespace(
        samples=[sample],
        eval=SimpleNamespace(model=model, task="state-kernel-k"),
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
    assert row["total"] == 1 + 1200 + 300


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
    assert row["total"] == 7 + 913 + 20


def test_a_trial_without_usage_has_no_tokens() -> None:
    sample = _sample(_usage())

    row = rows_from_log(_log(sample))[0]

    assert row["input"] == 0
    assert row["cached_input"] == 0
    assert row["output"] == 0
    assert row["reasoning"] == 0
    assert row["total"] == 0


def test_the_reasoning_of_a_provider_that_counts_it_inside_is_not_added() -> None:
    """MiniMax reports the reasoning as a detail of the completion tokens."""
    sample = _sample(
        _usage(
            input_tokens=10,
            input_tokens_cache_read=0,
            input_tokens_cache_write=0,
            output_tokens=3000,
            reasoning_tokens=2900,
        )
    )

    row = rows_from_log(_log(sample, MINIMAX))[0]

    assert row["billed"] == 3010
    assert row["total"] == 3010


def test_the_reasoning_of_gemini_is_inside_its_completion() -> None:
    """Google adds the thoughts to the candidates of the answer."""
    sample = _sample(
        _usage(
            input_tokens=10,
            input_tokens_cache_read=0,
            input_tokens_cache_write=0,
            output_tokens=3000,
            reasoning_tokens=2900,
        )
    )

    row = rows_from_log(_log(sample, GEMINI))[0]

    assert row["billed"] == 3010
    assert row["total"] == 3010


def test_the_reasoning_of_a_provider_that_counts_it_apart_is_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("analysis.exporter.reasoning_in_output", lambda name: False)
    sample = _sample(
        _usage(
            input_tokens=10,
            input_tokens_cache_read=0,
            input_tokens_cache_write=0,
            output_tokens=3000,
            reasoning_tokens=2900,
        )
    )

    row = rows_from_log(_log(sample, GEMINI))[0]

    assert row["total"] == 3010 + 2900
