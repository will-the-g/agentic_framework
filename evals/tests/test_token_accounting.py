"""Guarantee: the token accounting of a run says what the trials cost and why.

Guarantees guarded here:
- the tokens of a condition are broken down by type, and the calls and the
  tokens per call are said;
- the growth of the prompt is the growth of the history and of the state message;
- the calls that wrote past the limit of the output are named, and the tokens
  they wrote past it are said;
- a plan is estimated from the trials that measured the agent.
"""

from __future__ import annotations

from typing import Any

from analysis.tokens import (
    estimate_rows,
    growth_table,
    limit_table,
    over_limit,
    prediction,
    throughput,
    token_table,
)


def _call(prompt: int, output: int, reasoning: int = 0) -> dict[str, Any]:
    """One model call of a trial."""
    return {
        "seconds": 1.0,
        "answered": True,
        "prompt": prompt,
        "input": prompt,
        "cached": 0,
        "output": output,
        "reasoning": reasoning,
        "visible": output - reasoning,
    }


def _row(
    condition: str = "n",
    calls: list[dict[str, Any]] | None = None,
    guard: str = "",
    outcome: str = "success",
    chunk: str = "chunk-001",
    chunk_seconds: float = 60.0,
) -> dict[str, Any]:
    """One trial of a run."""
    detail = calls if calls is not None else [_call(100, 10)]
    return {
        "instance": "one",
        "template": "trip_budget",
        "kind": "A",
        "condition": condition,
        "trial": 1,
        "attempt": 1,
        "success": 1,
        "stale_use": 0,
        "over_invalidation": 0,
        "partial": 1.0,
        "input": sum(call["input"] for call in detail),
        "cached_input": sum(call["cached"] for call in detail),
        "output": sum(call["output"] for call in detail),
        "reasoning": sum(call["reasoning"] for call in detail),
        "billed": sum(call["prompt"] + call["output"] for call in detail),
        "total": sum(call["prompt"] + call["output"] + call["reasoning"] for call in detail),
        "calls": len(detail),
        "turns": len(detail),
        "tool_calls": 1,
        "refused": 0,
        "wall_time": 30.0,
        "hit_guard": guard,
        "chunk": chunk,
        "chunk_seconds": chunk_seconds,
        "call_detail": detail,
        "outcome": outcome,
    }


def test_the_token_table_says_the_types_and_the_calls() -> None:
    rows = [_row("n", [_call(100, 10), _call(200, 20)])]

    table = token_table(rows)

    assert "| n | 1 | 2 | 2.0 | 300 | 0 | 30 | 0 | 330 | 165 | 15 |" in table


def test_the_growth_table_says_how_the_prompt_grew() -> None:
    rows = [_row("n", [_call(100, 10), _call(300, 10), _call(600, 10)])]

    table = growth_table(rows)

    assert "| n | 1 | 3.0 | 100 | 600 | 250 | 1000 |" in table


def test_the_limit_table_names_the_calls_that_wrote_over_the_limit() -> None:
    rows = [_row("n", [_call(100, 10), _call(100, 9000)])]

    table = limit_table(rows, 4096)

    assert "| n | 2 | 1 | 9010 | 4904 |" in table
    assert over_limit(rows, 4096) == 4904


def test_the_estimate_leaves_out_the_trials_a_guard_cut() -> None:
    rows = [
        _row("n"),
        _row("n", guard="token"),
        _row("n", outcome="infrastructure_error"),
    ]

    kept = estimate_rows(rows)

    assert len(kept) == 1


def test_the_throughput_is_the_calls_of_the_chunks_that_ran() -> None:
    rows = [_row("n", chunk="chunk-001", chunk_seconds=60.0)]

    assert throughput(rows) == 1.0


def test_the_prediction_says_the_calls_the_tokens_and_the_hours() -> None:
    rows = [_row("n", [_call(100, 10)] * 2)]

    forecast = prediction(rows, {"n": 10}, 60.0)

    assert forecast["calls"] == 20.0
    assert forecast["tokens"] == 2200.0
    assert forecast["hours"] == 20.0 / 60.0 / 60.0
