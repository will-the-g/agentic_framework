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
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "turns",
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
        input_tokens, output_tokens, total_tokens = _usage(sample)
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
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "turns": int(store.get("turns", 0)),
                "wall_time": float(getattr(sample, "total_time", 0.0) or 0.0),
                "outcome": _outcome(score),
            }
        )
    return rows


def rows_from_log_file(path: Path) -> list[dict[str, Any]]:
    """One row per trial of the log at the path."""
    return rows_from_log(read_eval_log(str(path)))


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


def _usage(sample: Any) -> tuple[int, int, int]:
    """The tokens one trial used."""
    output = getattr(sample, "output", None)
    usage = getattr(output, "usage", None)
    if usage is None:
        return (0, 0, 0)
    return (
        int(getattr(usage, "input_tokens", 0) or 0),
        int(getattr(usage, "output_tokens", 0) or 0),
        int(getattr(usage, "total_tokens", 0) or 0),
    )


def _outcome(score: dict[str, Any]) -> str:
    """The label of a trial."""
    if int(score.get(SUCCESS, 0)):
        return "success"
    if int(score.get(STALE_USE, 0)):
        return "stale_use"
    if int(score.get(OVER_INVALIDATION, 0)):
        return "over_invalidation"
    return "failure"
