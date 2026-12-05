"""The report of a run: the numbers of every condition, and the differences.

The report is written from the rows of the run, so it can be written again later
without running anything. The differences are paired: the same instances, under
two conditions, with the standard error clustered by template.
"""

from __future__ import annotations

from typing import Any

from analysis.gates import conditions_of, gates, summary
from analysis.power import needed_instances
from analysis.power import table as power_table
from analysis.stats import paired_difference, pass_k_of

METRICS = ("success", "stale_use", "over_invalidation", "partial")
PASS_K = (1, 2, 3)
PAIRS = (
    ("k", "n"),
    ("k", "t"),
    ("k", "k-"),
    ("k", "s"),
    ("k", "c"),
    ("c", "n"),
    ("c", "t"),
    ("s", "n"),
    ("s", "t"),
    ("p", "t"),
    ("p", "n"),
)


def report(rows: list[dict[str, Any]]) -> str:
    """The report of a run, as markdown."""
    parts = [
        "# The run",
        "",
        condition_table(rows),
        "",
        difference_table(rows),
        "",
        "## The gates",
        "",
        summary(gates(rows)),
        "",
        power_section(rows),
        "",
    ]
    return "\n".join(parts)


def power_section(rows: list[dict[str, Any]]) -> str:
    """The power of a study of the size of this one, for the main comparison."""
    present = conditions_of(rows)
    state = next((name for name in ("k", "c") if name in present), "")
    if not state or "n" not in present:
        return ""
    left = [row for row in rows if str(row.get("condition", "")) == state]
    right = [row for row in rows if str(row.get("condition", "")) == "n"]
    needed = needed_instances(left, right, 0.10)
    return "\n".join(
        [
            "## The power of the next study",
            "",
            "The chance that a study of that size sees the effect, over the variance",
            "of the instances of this one.",
            "",
            power_table(left, right),
            "",
            f"A study of {needed.instances} instances reaches 80% power for a "
            f"difference of 10 points ({needed.power:.0%}).",
        ]
    )


def condition_table(rows: list[dict[str, Any]]) -> str:
    """The numbers of every condition of the run."""
    lines = [
        "| condition | trials | success | stale use | over-invalidation | partial | "
        "calls | tokens | malformed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for condition in conditions_of(rows):
        own = [row for row in rows if str(row.get("condition", "")) == condition]
        calls = sum(int(row.get("tool_calls", 0)) for row in own)
        refused = sum(int(row.get("refused", 0)) for row in own)
        lines.append(
            "| {name} | {trials} | {success:.1%} | {stale:.1%} | {over:.1%} | {partial:.2f} "
            "| {calls:.1f} | {tokens:.0f} | {malformed:.1%} |".format(
                name=condition,
                trials=len(own),
                success=_mean(own, "success"),
                stale=_mean(own, "stale_use"),
                over=_mean(own, "over_invalidation"),
                partial=_mean(own, "partial"),
                calls=_mean(own, "calls"),
                tokens=_mean(own, "total"),
                malformed=refused / calls if calls else 0.0,
            )
        )
    return "\n".join(lines)


def pass_k_table(rows: list[dict[str, Any]]) -> str:
    """The pass^k of every condition: the chance that k trials are all right."""
    header = "| condition | " + " | ".join(f"pass^{k}" for k in PASS_K) + " |"
    lines = [header, "|---|" + "---|" * len(PASS_K)]
    for condition in conditions_of(rows):
        own = [row for row in rows if str(row.get("condition", "")) == condition]
        numbers = [pass_k_of(own, k) for k in PASS_K]
        lines.append(f"| {condition} | " + " | ".join(f"{value:.2f}" for value in numbers) + " |")
    return "\n".join(lines)


def difference_table(rows: list[dict[str, Any]]) -> str:
    """The difference between the conditions the study compares, over the same instances."""
    lines = [
        "| comparison | metric | difference | 95% interval | instances | templates |",
        "|---|---|---|---|---|---|",
    ]
    for left, right, metric in _comparisons(rows):
        difference = paired_difference(
            [row for row in rows if str(row.get("condition", "")) == left],
            [row for row in rows if str(row.get("condition", "")) == right],
            metric=metric,
        )
        lines.append(
            f"| {left} - {right} | {metric} | {difference.mean:+.3f} | "
            f"[{difference.low:+.3f}, {difference.high:+.3f}] | "
            f"{difference.instances} | {difference.templates} |"
        )
    return "\n".join(lines)


def _comparisons(rows: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """The comparisons the report makes: the ones the study asks for, if they are there."""
    present = set(conditions_of(rows))
    comparisons = [
        (left, right, metric)
        for left, right in PAIRS
        if left in present and right in present
        for metric in METRICS
    ]
    return comparisons


def _mean(rows: list[dict[str, Any]], metric: str) -> float:
    """The mean of a metric over a set of rows."""
    if not rows:
        return 0.0
    return sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
