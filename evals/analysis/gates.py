"""The gates: what has to hold before the numbers of a run mean anything.

A study that crashed on a fifth of its trials, or whose tool calls were refused
in a tenth of the cases, does not measure the conditions; it measures the
crashes. The gates are the checks that say so, and they are computed over the
rows of the whole run, per condition and over all of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MALFORMED_RATE = 0.10
MAX_CRASHED = 0.0
MAX_GUARD = 0.02
MAX_STRINGIFIED = 0.0


@dataclass(frozen=True)
class Gate:
    """One gate of a run, and what it found."""

    name: str
    passed: bool
    detail: str


def gates(rows: list[dict[str, Any]]) -> list[Gate]:
    """The gates of a run, over every condition of it."""
    checks = [
        _no_crashes(rows),
        _the_malformed_rate(rows),
        _no_stringified_arguments(rows),
        _the_guard_rarely_fired(rows),
        _every_trial_answered(rows),
    ]
    for condition in conditions_of(rows):
        checks.append(_the_condition_answered(condition, rows))
    return checks


def conditions_of(rows: list[dict[str, Any]]) -> list[str]:
    """The conditions a run holds rows for, in the order they appear."""
    seen: list[str] = []
    for row in rows:
        condition = str(row.get("condition", ""))
        if condition and condition not in seen:
            seen.append(condition)
    return seen


def passed(gate_list: list[Gate]) -> bool:
    """True when every gate holds."""
    return all(gate.passed for gate in gate_list)


def summary(gate_list: list[Gate]) -> str:
    """The gates as a markdown table."""
    lines = ["| gate | result | numbers |", "|---|---|---|"]
    for gate in gate_list:
        result = "pass" if gate.passed else "fail"
        lines.append(f"| {gate.name} | {result} | {gate.detail} |")
    return "\n".join(lines)


def _no_crashes(rows: list[dict[str, Any]]) -> Gate:
    """Every trial of the run ended of its own accord."""
    total = len(rows)
    crashed = sum(1 for row in rows if row.get("outcome") == "error")
    share = crashed / total if total else 0.0
    return Gate(
        "no trial crashed",
        share <= MAX_CRASHED,
        f"{crashed} of {total} trial(s) crashed",
    )


def _the_malformed_rate(rows: list[dict[str, Any]]) -> Gate:
    """The kernel refused few tool calls."""
    calls = sum(int(row.get("tool_calls", 0)) for row in rows)
    refused = sum(int(row.get("refused", 0)) for row in rows)
    share = refused / calls if calls else 0.0
    return Gate(
        f"malformed tool calls under {MALFORMED_RATE:.0%} (H5)",
        share <= MALFORMED_RATE,
        f"{refused} of {calls} tool calls were refused ({share:.1%})",
    )


def _no_stringified_arguments(rows: list[dict[str, Any]]) -> Gate:
    """No tool call arrived with its arguments as a string."""
    worst = max((float(row.get("stringified_args", 0.0)) for row in rows), default=0.0)
    return Gate(
        "no tool call arrived as a string",
        worst <= MAX_STRINGIFIED,
        f"the worst trial had {worst:.1%} stringified arguments",
    )


def _the_guard_rarely_fired(rows: list[dict[str, Any]]) -> Gate:
    """The runaway guard did not have to cut the run short."""
    total = len(rows)
    cut = sum(1 for row in rows if row.get("hit_guard"))
    share = cut / total if total else 0.0
    return Gate(
        "the runaway guard rarely fired",
        share <= MAX_GUARD,
        f"{cut} of {total} trial(s) were cut by a guard",
    )


def _every_trial_answered(rows: list[dict[str, Any]]) -> Gate:
    """Every trial of the run handed in an answer.

    A trial that answered wrongly has answered: what is measured here is the
    trial that said nothing at all.
    """
    total = len(rows)
    silent = sum(1 for row in rows if not int(row.get("submitted", 0)))
    share = silent / total if total else 0.0
    return Gate(
        "every trial handed in an answer",
        share <= MAX_CRASHED,
        f"{silent} of {total} trial(s) answered nothing",
    )


def _the_condition_answered(condition: str, rows: list[dict[str, Any]]) -> Gate:
    """One condition of the run handed in an answer in every trial."""
    own = [row for row in rows if str(row.get("condition", "")) == condition]
    silent = sum(1 for row in own if not int(row.get("submitted", 0)))
    return Gate(
        f"the condition {condition} answered in every trial",
        not silent,
        f"{silent} of {len(own)} trial(s) answered nothing",
    )
