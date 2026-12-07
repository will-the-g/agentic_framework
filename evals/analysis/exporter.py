"""The exporter: one tidy row per trial, out of an Inspect log."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from inspect_ai.log import EvalLog, read_eval_log

from analysis import infra
from config.study import model_name_of, reasoning_in_output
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
    "billed",
    "total",
    "calls",
    "turns",
    "tool_calls",
    "refused",
    "rules",
    "flags",
    "stringified_args",
    "summary_calls",
    "world_refusals",
    "submitted",
    "depth",
    "on_time",
    "premature",
    "hit_guard",
    "wall_time",
    "chunk",
    "chunk_seconds",
    "latencies",
    "call_detail",
    "truncated_calls",
    "empty_calls",
    "provider_wait",
    "stalled",
    "outcome",
    "long_first_use",
    "long_event_turn",
    "long_out_of_view",
    "long_nudged",
    "long_growth",
    "long_window_tokens",
    "long_event_growth",
    "long_track",
)


def rows_from_log(log: EvalLog) -> list[dict[str, Any]]:
    """One row per trial of a log."""
    rows: list[dict[str, Any]] = []
    reasoning_separate = not reasoning_in_output(model_name_of(str(log.eval.model)))
    for sample in log.samples or []:
        score = _score(sample)
        metadata = sample.metadata or {}
        store = sample.store or {}
        usage = _usage(sample)
        summary = _summary_usage(store)
        flags = list(store.get("flags", []) or [])
        wall_time = float(getattr(sample, "total_time", 0.0) or 0.0)
        calls = _calls(sample, store)
        detail = _call_detail(sample, wall_time)
        intervals = _call_intervals(sample, wall_time)
        threshold = infra.stall_seconds()
        wait = infra.provider_wait(intervals, threshold)
        stalled = any(infra.is_stall(call, threshold) for call in intervals)
        cut = _hit_guard(sample)
        reasoning = usage[3] + summary["reasoning"]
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
                "reasoning": reasoning,
                "billed": usage[0] + usage[1] + usage[2]
                + summary["input"]
                + summary["cached_input"]
                + summary["output"],
                "total": usage[0] + usage[1] + usage[2]
                + summary["input"]
                + summary["cached_input"]
                + summary["output"]
                + (reasoning if reasoning_separate else 0),
                "calls": calls + int(store.get("summary_calls", 0)),
                "turns": int(store.get("turns", 0)),
                "tool_calls": len(flags),
                "refused": _refused(flags),
                "rules": _rules(flags),
                "flags": flags,
                "stringified_args": _stringified(flags),
                "summary_calls": int(store.get("summary_calls", 0)),
                "world_refusals": int(store.get("world_refusals", 0)),
                "submitted": int(store.get("submission") is not None),
                "depth": int(metadata.get("depth", 0)),
                "on_time": _on_time(store),
                "premature": int(store.get("premature", 0)),
                "hit_guard": cut,
                "wall_time": wall_time,
                "chunk": _chunk_of(log),
                "chunk_seconds": _chunk_seconds(log),
                "latencies": [call["seconds"] for call in detail],
                "call_detail": detail,
                "truncated_calls": _truncated(sample),
                "empty_calls": _empty(sample),
                "provider_wait": wait,
                "stalled": stalled,
                "outcome": str(store.get("long_outcome") or "")
                or infra.outcome_label(
                    score, infra.is_infrastructure(bool(cut), wall_time, wait, stalled)
                ),
                "long_first_use": int(store.get("long_first_use", 0) or 0),
                "long_event_turn": int(store.get("long_event_turn", 0) or 0),
                "long_out_of_view": int(store.get("long_out_of_view", 0) or 0),
                "long_nudged": int(store.get("long_nudged", 0) or 0),
                "long_growth": int(store.get("long_growth", 0) or 0),
                "long_window_tokens": int(store.get("long_window_tokens", 0) or 0),
                "long_event_growth": int(store.get("long_event_growth", 0) or 0),
                "long_track": int(store.get("long_track", 0) or 0),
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
    """When each model call of a trial started and ended, and what it sent.

    A call that answered carries its own duration. A call that was still waiting
    when the trial ended carries the wait: the trial was held up by the provider
    until the guard cut it. A call that produced nothing at all is a call the
    provider never answered.
    """
    calls: list[infra.Call] = []
    for event in _model_events(sample):
        start = float(getattr(event, "working_start", 0.0) or 0.0)
        working = getattr(event, "working_time", None)
        answered = working is not None
        end = start + float(working or 0.0) if answered else wall_time
        usage = getattr(getattr(event, "output", None), "usage", None)
        tokens_in, cached, output, reasoning = _usage_of(usage)
        calls.append(
            infra.Call(start, end, answered, bool(tokens_in + cached + output + reasoning))
        )
    return calls


def _call_detail(sample: Any, wall_time: float) -> list[dict[str, Any]]:
    """Every model call of a trial: how long it took and what it cost.

    The prompt of a call is the whole history the provider was sent, so the
    series of the prompts is the growth of the history and of the state message.
    The visible output is what the provider wrote besides its reasoning.
    """
    detail: list[dict[str, Any]] = []
    events = _model_events(sample)
    for event, call in zip(events, _call_intervals(sample, wall_time), strict=True):
        usage = getattr(getattr(event, "output", None), "usage", None)
        tokens_in, cached, output, reasoning = _usage_of(usage)
        detail.append(
            {
                "seconds": round(call.seconds, 3),
                "answered": call.answered,
                "prompt": tokens_in + cached,
                "input": tokens_in,
                "cached": cached,
                "output": output,
                "reasoning": reasoning,
                "visible": max(0, output - reasoning),
            }
        )
    return detail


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


def _truncated(sample: Any) -> int:
    """The calls the provider cut short because the output limit was reached.

    The providers name the reason differently: the OpenAI-compatible ones say
    `length` and some say `max_tokens`.
    """
    count = 0
    for event in _model_events(sample):
        reason = str(getattr(getattr(event, "output", None), "stop_reason", "") or "")
        if reason in ("length", "max_tokens"):
            count += 1
    return count


def _empty(sample: Any) -> int:
    """The calls the model answered with neither text nor a tool call."""
    count = 0
    for event in _model_events(sample):
        output = getattr(event, "output", None)
        if output is None:
            continue
        completion = str(getattr(output, "completion", "") or "").strip()
        calls = [
            call
            for choice in getattr(output, "choices", None) or []
            for call in getattr(choice.message, "tool_calls", None) or []
        ]
        if not completion and not calls:
            count += 1
    return count


def _chunk_of(log: EvalLog) -> str:
    """The chunk a trial belongs to, so the rows of a chunk can be told apart."""
    location = getattr(log, "location", "") or ""
    return Path(str(location)).stem


def _chunk_seconds(log: EvalLog) -> float:
    """How long the chunk of a trial ran, so the throughput can be measured."""
    stats = getattr(log, "stats", None)
    started = _moment(getattr(stats, "started_at", None))
    completed = _moment(getattr(stats, "completed_at", None))
    if started is None or completed is None:
        return 0.0
    return float((completed - started).total_seconds())


def _moment(value: Any) -> datetime | None:
    """A moment of a log, which is a datetime or the text of one."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None
