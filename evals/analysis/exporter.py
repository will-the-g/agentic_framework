"""The exporter: one tidy row per trial, out of an Inspect log."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from inspect_ai.log import EvalLog, read_eval_log

from analysis import infra
from scorers.grader import OVER_INVALIDATION, PARTIAL, STALE_USE, SUCCESS

COLUMNS = (
    "instance",
    "trial_id",
    "template",
    "kind",
    "condition",
    "model",
    "trial",
    "attempt",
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
    "tool_calls",
    "refused",
    "rules",
    "stringified_args",
    "summary_calls",
    "world_refusals",
    "submitted",
    "depth",
    "on_time",
    "premature",
    "hit_guard",
    "wall_time",
    "latencies",
    "provider_wait",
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
        summary = _summary_usage(store)
        flags = list(store.get("flags", []) or [])
        wall_time = float(getattr(sample, "total_time", 0.0) or 0.0)
        calls = _calls(sample, store)
        wait = infra.provider_wait(_call_intervals(sample, wall_time), infra.stall_seconds())
        cut = _hit_guard(sample)
        rows.append(
            {
                "instance": str(metadata.get("hash", sample.id)),
                "trial_id": str(sample.id),
                "template": str(metadata.get("template", "")),
                "kind": str(metadata.get("kind", "")),
                "condition": str(metadata.get("condition", "")),
                "model": str(log.eval.model),
                "trial": int(sample.epoch or 1),
                "attempt": int(metadata.get("attempt", 1) or 1),
                "success": int(score.get(SUCCESS, 0)),
                "stale_use": int(score.get(STALE_USE, 0)),
                "over_invalidation": int(score.get(OVER_INVALIDATION, 0)),
                "partial": float(score.get(PARTIAL, 0.0)),
                "input": usage[0] + summary["input"],
                "cached_input": usage[1] + summary["cached_input"],
                "output": usage[2] + summary["output"],
                "reasoning": usage[3] + summary["reasoning"],
                "total": usage[4] + summary["input"] + summary["cached_input"]
                + summary["output"] + summary["reasoning"],
                "calls": calls + int(store.get("summary_calls", 0)),
                "turns": int(store.get("turns", 0)),
                "tool_calls": len(flags),
                "refused": _refused(flags),
                "rules": _rules(flags),
                "stringified_args": _stringified(flags),
                "summary_calls": int(store.get("summary_calls", 0)),
                "world_refusals": int(store.get("world_refusals", 0)),
                "submitted": int(store.get("submission") is not None),
                "depth": int(metadata.get("depth", 0)),
                "on_time": _on_time(store),
                "premature": int(store.get("premature", 0)),
                "hit_guard": cut,
                "wall_time": wall_time,
                "latencies": _latencies(sample, wall_time),
                "provider_wait": wait,
                "outcome": infra.outcome_label(
                    score, infra.is_infrastructure(bool(cut), wall_time, wait)
                ),
            }
        )
    return rows


def _summary_usage(store: dict[str, Any]) -> dict[str, int]:
    """The tokens the summariser of the condition spent, or nothing."""
    usage = store.get("summary_usage")
    if not isinstance(usage, dict):
        return {"input": 0, "cached_input": 0, "output": 0, "reasoning": 0}
    return {
        "input": int(usage.get("input", 0)),
        "cached_input": int(usage.get("cached_input", 0)),
        "output": int(usage.get("output", 0)),
        "reasoning": int(usage.get("reasoning", 0)),
    }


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
    together. The counts are the ones of the whole trial, summed over its model
    calls, because that is what the runaway guard of a sample counts; the last
    call alone would hide the growth of a prompt.
    """
    rows = [_call_usage(event) for event in _model_events(sample)]
    if not rows:
        rows = [_sample_usage(sample)]
    input_tokens = sum(row[0] for row in rows)
    cached = sum(row[1] for row in rows)
    output = sum(row[2] for row in rows)
    reasoning = sum(row[3] for row in rows)
    return (input_tokens, cached, output, reasoning, input_tokens + cached + output + reasoning)


def _model_events(sample: Any) -> list[Any]:
    """The model calls of a trial."""
    return [
        event
        for event in (getattr(sample, "events", None) or [])
        if getattr(event, "event", "") == "model"
    ]


def _call_intervals(sample: Any, wall_time: float) -> list[infra.Call]:
    """When each model call of a trial started and ended.

    A call that answered carries its own duration. A call that was still waiting
    when the trial ended carries the wait: the trial was held up by the provider
    until the guard cut it.
    """
    calls: list[infra.Call] = []
    for event in _model_events(sample):
        start = float(getattr(event, "working_start", 0.0) or 0.0)
        working = getattr(event, "working_time", None)
        answered = working is not None
        end = start + float(working or 0.0) if answered else wall_time
        calls.append(infra.Call(start, end, answered))
    return calls


def _latencies(sample: Any, wall_time: float) -> list[float]:
    """The seconds each model call of a trial took."""
    return [round(call.seconds, 3) for call in _call_intervals(sample, wall_time)]


def _call_usage(event: Any) -> tuple[int, int, int, int]:
    """The tokens of one model call."""
    usage = getattr(getattr(event, "output", None), "usage", None)
    return _usage_of(usage)


def _sample_usage(sample: Any) -> tuple[int, int, int, int]:
    """The tokens of the last model call of a trial."""
    usage = getattr(getattr(sample, "output", None), "usage", None)
    return _usage_of(usage)


def _usage_of(usage: Any) -> tuple[int, int, int, int]:
    """The input, cached input, output and reasoning tokens of a usage."""
    if usage is None:
        return (0, 0, 0, 0)
    return (
        int(getattr(usage, "input_tokens", 0) or 0),
        int(getattr(usage, "input_tokens_cache_read", 0) or 0)
        + int(getattr(usage, "input_tokens_cache_write", 0) or 0),
        int(getattr(usage, "output_tokens", 0) or 0),
        int(getattr(usage, "reasoning_tokens", 0) or 0),
    )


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


def _refused(flags: list[dict[str, Any]]) -> int:
    """How many tool calls the kernel refused."""
    return sum(1 for call in flags if call.get("refused"))


def _rules(flags: list[dict[str, Any]]) -> dict[str, int]:
    """The rules the kernel refused a call by, and how often."""
    rules: dict[str, int] = {}
    for call in flags:
        rule = str(call.get("rule", ""))
        if not rule:
            continue
        rules[rule] = rules.get(rule, 0) + 1
    return rules


def _on_time(store: dict[str, Any]) -> bool | None:
    """Whether the change of the trial arrived on its turn, when the trial had one."""
    value = store.get("on_time")
    return value if isinstance(value, bool) else None


def _hit_guard(sample: Any) -> str:
    """Which runaway guard the trial hit, if any."""
    limit = getattr(sample, "limit", None)
    if limit is None:
        return ""
    return str(getattr(limit, "type", "guard"))
