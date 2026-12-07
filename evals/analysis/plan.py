"""The plan of a live run: what it would cost, estimated from a dry run.

The rows of an offline run say how many calls a trial makes and how many tokens
it spends under each condition. The plan multiplies those by the trials a live
run would hold, so the cost is known before a call is spent. The token counts of
an offline run are the harness's own estimate, not a provider's: they say how
the prompt grows, not what a provider will bill.
"""

from __future__ import annotations

from typing import Any

from analysis.gates import conditions_of


def plan(rows: list[dict[str, Any]], trials: dict[str, int]) -> str:
    """The calls and the tokens a live run would spend, per condition.

    The tokens are the ones the provider bills: the prompt and the completion.
    The reasoning is inside the completion, so it is not counted twice. A
    condition the rows do not hold is estimated by the mean of the conditions they
    do hold.
    """
    lines = [
        "| condition | trials | calls per trial | tokens per trial | calls | tokens |",
        "|---|---|---|---|---|---|",
    ]
    total_calls = 0.0
    total_tokens = 0.0
    overall = _mean(rows, "calls"), _mean(rows, "billed")
    for condition in _conditions(rows, trials):
        own = [row for row in rows if str(row.get("condition", "")) == condition]
        count = int(trials.get(condition, 0))
        calls = _mean(own, "calls") if own else overall[0]
        tokens = _mean(own, "billed") if own else overall[1]
        total_calls += calls * count
        total_tokens += tokens * count
        lines.append(
            f"| {condition} | {count} | {calls:.1f} | {tokens:.0f} | "
            f"{calls * count:.0f} | {tokens * count:.0f} |"
        )
    lines.append(
        f"| all | {sum(trials.values())} | | | {total_calls:.0f} | {total_tokens:.0f} |"
    )
    return "\n".join(lines)


def trials_per_condition(
    templates: int, kinds: int, instances: int, epochs: int
) -> dict[str, int]:
    """The trials of a run, for the conditions of the study."""
    count = templates * kinds * instances * epochs
    return {condition: count for condition in ("n", "t", "p", "s", "k", "k-")}


def _conditions(rows: list[dict[str, Any]], trials: dict[str, int]) -> list[str]:
    """The conditions of the plan: the ones the rows hold and the ones the run wants."""
    names = list(conditions_of(rows))
    for name in trials:
        if name not in names:
            names.append(name)
    return names


def _mean(rows: list[dict[str, Any]], metric: str) -> float:
    """The mean of a metric over a set of rows."""
    if not rows:
        return 0.0
    return sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
