"""The exporter: one tidy row per trial, out of an Inspect log."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from inspect_ai.log import EvalLog, read_eval_log

from scorers.grader import OVER_INVALIDATION, PARTIAL, STALE_USE, SUCCESS

COLUMNS = (
    "instance",
    "template",
    "kind",
    "condition",
    "model",
    "trial",
    "success",
    "stale_use",
    "over_invalidation",
    "partial",
    "input",
    "cached_input",
    "output",
    "reasoning",
    "total",
    "calls",
    "turns",
    "stringified_args",
    "wall_time",
    "outcome",
)


def rows_from_log(log: EvalLog) -> list[dict[str, Any]]:
    """One row per trial of a log."""
    rows: list[dict[str, Any]] = []
    for sample in log.samples or []:
        score = _score(sample)
        metadata = sample.metadata or {}
        store = sample.store or {}
        usage = _usage(sample)
        flags = list(store.get("flags", []) or [])
        rows.append(
            {
                "instance": str(sample.id),
                "template": str(metadata.get("template", "")),
                "kind": str(metadata.get("kind", "")),
                "condition": str(metadata.get("condition", "")),
                "model": str(log.eval.model),
                "trial": int(sample.epoch or 1),
                "success": int(score.get(SUCCESS, 0)),
                "stale_use": int(score.get(STALE_USE, 0)),
                "over_invalidation": int(score.get(OVER_INVALIDATION, 0)),
                "partial": float(score.get(PARTIAL, 0.0)),
                "input": usage[0],
                "cached_input": usage[1],
                "output": usage[2],
                "reasoning": usage[3],
                "total": usage[4],
                "calls": _calls(sample, store),
                "turns": int(store.get("turns", 0)),
                "stringified_args": _stringified(flags),
                "wall_time": float(getattr(sample, "total_time", 0.0) or 0.0),
                "outcome": _outcome(score),
            }
        )
    return rows


def rows_from_log_file(path: Path) -> list[dict[str, Any]]:
    """One row per trial of the log at the path."""
    return rows_from_log(read_eval_log(str(path)))


def logs_in(log_dir: Path) -> list[Any]:
    """The logs of a run, read back from the log directory."""
    logs: list[Any] = []
    for path in sorted(log_dir.glob("*.eval")):
        try:
            logs.append(read_eval_log(str(path)))
        except Exception:
            continue
    return logs


def logs_of(result: Any) -> list[Any]:
    """The logs of an eval_set call, whatever shape it answered with."""
    if isinstance(result, tuple):
        result = result[-1] if result else []
    if not isinstance(result, list):
        return []
    return [item for item in result if hasattr(item, "samples")]


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the rows as a JSON list, one file per run.

    The rows are written to a temporary file and renamed over the target, so a
    crash never leaves half a file behind.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _score(sample: Any) -> dict[str, Any]:
    """The values of the grader for one trial."""
    scores = getattr(sample, "scores", None) or {}
    for score in scores.values():
        value = getattr(score, "value", None)
        if isinstance(value, dict):
            return dict(value)
    return {}


def _usage(sample: Any) -> tuple[int, int, int, int, int]:
    """The tokens of a trial: input, cached input, output, reasoning and their sum.

    Inspect counts the input tokens that were charged at the full rate: the tokens
    that came from the cache are counted apart, so the true input is the two
    together. The total is the sum of the columns, so nothing is counted twice.
    """
    usage = getattr(getattr(sample, "output", None), "usage", None)
    if usage is None:
        return (0, 0, 0, 0, 0)
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    cached = int(getattr(usage, "input_tokens_cache_read", 0) or 0) + int(
        getattr(usage, "input_tokens_cache_write", 0) or 0
    )
    output = int(getattr(usage, "output_tokens", 0) or 0)
    reasoning = int(getattr(usage, "reasoning_tokens", 0) or 0)
    return (input_tokens, cached, output, reasoning, input_tokens + cached + output + reasoning)


def _calls(sample: Any, store: dict[str, Any]) -> int:
    """How many model calls the trial made, retries included."""
    events = getattr(sample, "events", None) or []
    calls = sum(1 for event in events if getattr(event, "event", "") == "model")
    return calls or int(store.get("calls", 0))


def _stringified(flags: list[dict[str, Any]]) -> float:
    """The share of tool calls whose arguments arrived as a string."""
    if not flags:
        return 0.0
    return sum(1 for call in flags if call.get("stringified")) / len(flags)


def _outcome(score: dict[str, Any]) -> str:
    """The label of a trial."""
    if int(score.get(SUCCESS, 0)):
        return "success"
    if int(score.get(STALE_USE, 0)):
        return "stale_use"
    if int(score.get(OVER_INVALIDATION, 0)):
        return "over_invalidation"
    return "failure"
