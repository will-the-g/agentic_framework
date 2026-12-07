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


def preflight(rows: list[dict[str, Any]]) -> list[Gate]:
    """The gate of the tasks, read on the data of the calibration.

    The baseline has to be in the middle: a baseline that never gets it right
    means the tasks are broken, and a baseline that always gets it right means
    they are saturated and the conditions have nothing to be different.
    """
    own = [
        row
        for row in rows
        if str(row.get("condition", "")) == "n"
        and str(row.get("kind", "")) in ("A", "B", "C")
    ]
    if not own:
        return [Gate("the baseline is in the middle", False, "the run holds no baseline trials")]
    success = sum(int(row.get("success", 0)) for row in own) / len(own)
    return [
        Gate(
            "the baseline is in the middle",
            0.0 < success < 1.0,
            f"N scored {success:.1%} on the kinds A to C, over {len(own)} trial(s)",
        )
    ]


def task_gate(rows: list[dict[str, Any]], infra_limit: float = 0.05) -> list[Gate]:
    """The gate of the tasks, read on the data of a round.

    The iteration stops when the tasks are broken or saturated, when a kind is
    impossible for every condition, or when the provider fails so often that the
    numbers of the round are not the numbers of the conditions.
    """
    checks: list[Gate] = []
    counted = [row for row in rows if str(row.get("outcome", "")) != "infrastructure_error"]
    own = [
        row
        for row in counted
        if str(row.get("condition", "")) == "n"
        and str(row.get("kind", "")) in ("A", "B", "C")
    ]
    if own:
        success = sum(int(row.get("success", 0)) for row in own) / len(own)
        checks.append(
            Gate(
                "the baseline is in the middle",
                0.0 < success < 1.0,
                f"N scored {success:.1%} on the kinds A to C, over {len(own)} trial(s)",
            )
        )
    for kind in ("A", "B", "C", "D", "E"):
        of_kind = [row for row in counted if str(row.get("kind", "")) == kind]
        if not of_kind:
            continue
        solved: set[str] = set()
        for condition in conditions_of(of_kind):
            own = [row for row in of_kind if str(row.get("condition", "")) == condition]
            if sum(int(row.get("success", 0)) for row in own) > 0:
                solved.add(condition)
        checks.append(
            Gate(
                f"the kind {kind} is possible for every condition",
                len(solved) == len(conditions_of(of_kind)),
                f"{len(solved)} of {len(conditions_of(of_kind))} condition(s) solved it once",
            )
        )
    if rows:
        failed = sum(1 for row in rows if str(row.get("outcome", "")) == "infrastructure_error")
        share = failed / len(rows)
        checks.append(
            Gate(
                f"the infrastructure errors under {infra_limit:.0%}",
                share <= infra_limit,
                f"{failed} of {len(rows)} trial(s) were cut by the provider",
            )
        )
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
