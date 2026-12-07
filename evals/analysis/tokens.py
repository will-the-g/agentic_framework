"""The token accounting of a run: what a trial cost, and what made it cost that.

The rows carry the tokens of every model call of a trial, so the accounting can
be read back from the logs of a run that is over: the prompt that grows with the
history and with the state message, the completion the provider wrote, and the
part of that completion that was reasoning.

The reasoning is inside the completion the provider counts, so a row that adds
the two counts them twice. The tables here say what the provider billed and what
the rows report.
"""

from __future__ import annotations

from typing import Any

from analysis.gates import conditions_of
from analysis.infra import OUTCOME

OUTPUT_LIMIT = 4096


def token_table(rows: list[dict[str, Any]]) -> str:
    """The tokens of every condition, by type, by calls and per call."""
    lines = [
        "| condition | trials | calls | calls per trial | input | cached input | output "
        "| reasoning | billed | tokens per call | output per call |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for condition in conditions_of(rows):
        own = _of(rows, condition)
        calls = _sum(own, "calls")
        lines.append(
            "| {name} | {trials} | {calls} | {per_trial:.1f} | {inp} | {cached} | {out} "
            "| {rea} | {billed} | {per_call:.0f} | {out_call:.0f} |".format(
                name=condition,
                trials=len(own),
                calls=calls,
                per_trial=calls / len(own) if own else 0.0,
                inp=_sum(own, "input"),
                cached=_sum(own, "cached_input"),
                out=_sum(own, "output"),
                rea=_sum(own, "reasoning"),
                billed=_billed(own),
                per_call=_billed(own) / calls if calls else 0.0,
                out_call=_sum(own, "output") / calls if calls else 0.0,
            )
        )
    return "\n".join(lines)


def growth_table(rows: list[dict[str, Any]]) -> str:
    """How the prompt of a trial grows over its calls.

    The prompt of a call is the whole history the provider was sent, so the
    growth of the prompt is the growth of the history and of the state message.
    """
    lines = [
        "| condition | trials | calls per trial | prompt at the first call "
        "| prompt at the last call | growth per call | prompt per trial |",
        "|---|---|---|---|---|---|---|",
    ]
    for condition in conditions_of(rows):
        own = _of(rows, condition)
        firsts = [_first_prompt(row) for row in own]
        lasts = [_last_prompt(row) for row in own]
        growths = [
            (last - first) / max(1, len(row.get("call_detail", [])) - 1)
            for row, first, last in zip(own, firsts, lasts, strict=True)
            if len(row.get("call_detail", [])) > 1
        ]
        lines.append(
            "| {name} | {trials} | {calls:.1f} | {first:.0f} | {last:.0f} | {growth:.0f} "
            "| {per_trial:.0f} |".format(
                name=condition,
                trials=len(own),
                calls=_sum(own, "calls") / len(own) if own else 0.0,
                first=_mean(firsts),
                last=_mean(lasts),
                growth=_mean(growths),
                per_trial=_sum(own, "input") + _sum(own, "cached_input"),
            )
        )
    return "\n".join(lines)


def limit_table(rows: list[dict[str, Any]], limit: int = OUTPUT_LIMIT) -> str:
    """The calls that wrote more than the limit of the output.

    A call that wrote over the limit is a call the provider was not asked to
    stop: the tokens it wrote past the limit are the ones a limit in force would
    have saved.
    """
    lines = [
        "| condition | calls | calls over the limit | tokens written | tokens over the limit "
        "| share of the tokens |",
        "|---|---|---|---|---|---|",
    ]
    for condition in conditions_of(rows):
        own = _of(rows, condition)
        calls = _calls_of(own)
        over = _over_limit(own, limit)
        written = _written(own)
        share = (sum(over) / written) if written else 0.0
        lines.append(
            f"| {condition} | {calls} | {len(over)} | {written} | {sum(over)} | {share:.1%} |"
        )
    return "\n".join(lines)


def over_limit(rows: list[dict[str, Any]], limit: int = OUTPUT_LIMIT) -> int:
    """The tokens the calls of the rows wrote past the limit of the output."""
    return sum(_over_limit(rows, limit))


def written(rows: list[dict[str, Any]]) -> int:
    """The tokens the calls of the rows wrote, the reasoning included."""
    return _written(rows)


def billed(rows: list[dict[str, Any]]) -> int:
    """The tokens the provider billed: the prompt and the completion."""
    return _billed(rows)


def estimate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows a plan is estimated from: the trials that measured the agent.

    A trial a guard cut is left out: it says what the guard does, not what a
    trial of the condition costs. The infrastructure errors are left out for the
    same reason.
    """
    return [
        row
        for row in rows
        if not row.get("hit_guard") and str(row.get("outcome", "")) != OUTCOME
    ]


def throughput(rows: list[dict[str, Any]]) -> float:
    """The model calls a minute, as the run was observed to make them.

    The chunks that a guard cut are left out: they waited for the provider, not
    for the agent, and they say nothing about the speed of the work.
    """
    seconds = 0.0
    calls = 0
    for own in _chunks(rows).values():
        if any(row.get("hit_guard") for row in own):
            continue
        span = max(float(row.get("chunk_seconds", 0.0)) for row in own)
        if span <= 0:
            continue
        seconds += span
        calls += _calls_of(own)
    if seconds <= 0:
        return 0.0
    return calls / (seconds / 60.0)


def prediction(
    rows: list[dict[str, Any]], trials: dict[str, int], per_minute: float
) -> dict[str, float]:
    """What a run of the given trials would cost, at the throughput observed.

    The calls and the tokens come from the trials that measured the agent; the
    hours come from the throughput the run was observed to make its calls at.
    """
    calls = 0.0
    tokens = 0.0
    for condition, count in trials.items():
        own = [row for row in rows if str(row.get("condition", "")) == condition]
        calls += _mean([float(row.get("calls", 0.0)) for row in own]) * count
        tokens += _mean([float(row.get("billed", 0.0)) for row in own]) * count
    hours = calls / per_minute / 60.0 if per_minute else 0.0
    return {"calls": calls, "tokens": tokens, "hours": hours}


def _of(rows: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    """The rows of one condition."""
    return [row for row in rows if str(row.get("condition", "")) == condition]


def _chunks(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The rows of every chunk of a run."""
    chunks: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        chunks.setdefault(str(row.get("chunk", "")), []).append(row)
    return chunks


def _calls_of(rows: list[dict[str, Any]]) -> int:
    """How many model calls the rows made."""
    return sum(int(row.get("calls", 0)) for row in rows)


def _billed(rows: list[dict[str, Any]]) -> int:
    """The tokens the provider billed: the prompt and the completion."""
    return (
        _sum(rows, "input")
        + _sum(rows, "cached_input")
        + _sum(rows, "output")
    )

def _written(rows: list[dict[str, Any]]) -> int:
    """The tokens the calls wrote, the reasoning included."""
    return sum(
        int(call.get("output", 0))
        for row in rows
        for call in row.get("call_detail", [])
    )


def _over_limit(rows: list[dict[str, Any]], limit: int) -> list[int]:
    """The tokens every call wrote past the limit of the output."""
    return [
        int(call.get("output", 0)) - limit
        for row in rows
        for call in row.get("call_detail", [])
        if int(call.get("output", 0)) > limit
    ]


def _first_prompt(row: dict[str, Any]) -> float:
    """The prompt of the first call of a trial."""
    detail = list(row.get("call_detail", []))
    return float(detail[0].get("prompt", 0)) if detail else 0.0


def _last_prompt(row: dict[str, Any]) -> float:
    """The prompt of the last call of a trial."""
    detail = list(row.get("call_detail", []))
    return float(detail[-1].get("prompt", 0)) if detail else 0.0


def _sum(rows: list[dict[str, Any]], metric: str) -> int:
    """The sum of a metric over a set of rows."""
    return sum(int(row.get(metric, 0)) for row in rows)


def _mean(values: list[float]) -> float:
    """The mean of a list of numbers."""
    if not values:
        return 0.0
    return sum(values) / len(values)