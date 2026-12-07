"""The calibration of the settings of the study: which pair the model runs with.

The study runs against a provider that writes as much as it wants unless the
request says otherwise. The calibration runs the same trials under a matrix of
settings and says what each of them measured: the share of the calls the output
limit cut, the malformed calls, the empty answers, the success, the tokens and
the calls a trial cost, and the stalls of the provider.

The setting the study takes is the cheapest one whose calls are hardly cut and
whose success is within five points of the best setting.
"""

from __future__ import annotations

from typing import Any

from analysis.infra import latest

TRUNCATED_SHARE = 0.02
SUCCESS_MARGIN = 0.05


def cell_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What one setting of the calibration measured.

    Only the last attempt of every trial counts: a trial that was run again
    keeps its earlier attempt in the log, and the earlier attempt is not what the
    setting measured.
    """
    rows = latest(rows)
    calls = sum(int(row.get("calls", 0)) for row in rows)
    tool_calls = sum(int(row.get("tool_calls", 0)) for row in rows)
    refused = sum(int(row.get("refused", 0)) for row in rows)
    truncated = sum(int(row.get("truncated_calls", 0)) for row in rows)
    empty = sum(int(row.get("empty_calls", 0)) for row in rows)
    stalls = sum(1 for row in rows if row.get("stalled"))
    return {
        "trials": len(rows),
        "calls": calls,
        "truncated": truncated,
        "truncated_share": truncated / calls if calls else 0.0,
        "empty": empty,
        "empty_share": empty / calls if calls else 0.0,
        "malformed": refused / tool_calls if tool_calls else 0.0,
        "success": _mean(rows, "success"),
        "tokens": _mean(rows, "billed"),
        "calls_per_trial": calls / len(rows) if rows else 0.0,
        "stalls": stalls,
        "infra": sum(1 for row in rows if str(row.get("outcome", "")) == "infrastructure_error"),
    }


def report(cells: dict[str, dict[str, Any]]) -> str:
    """The table of the calibration: every setting and what it measured."""
    lines = [
        "| setting | trials | calls | cut by the limit | empty | malformed | success "
        "| tokens per trial | calls per trial | stalls |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, cell in cells.items():
        lines.append(
            f"| {name} | {cell['trials']} | {cell['calls']} | {cell['truncated_share']:.1%} "
            f"| {cell['empty_share']:.1%} | {cell['malformed']:.1%} | {cell['success']:.1%} "
            f"| {cell['tokens']:.0f} | {cell['calls_per_trial']:.1f} | {cell['stalls']} |"
        )
    lines.append("")
    return "\n".join(lines)


def choose(cells: dict[str, dict[str, Any]]) -> str:
    """The setting the study takes, and why.

    The cheapest setting whose calls are hardly cut and whose success is within
    five points of the best setting wins. The cost of a setting is its tokens.
    """
    if not cells:
        return ""
    best = max(cell["success"] for cell in cells.values())
    eligible = [
        (name, cell)
        for name, cell in cells.items()
        if cell["truncated_share"] <= TRUNCATED_SHARE
        and cell["success"] >= best - SUCCESS_MARGIN
    ]
    if not eligible:
        return ""
    name, cell = min(eligible, key=lambda row: (row[1]["tokens"], row[0]))
    return (
        f"{name}: {cell['truncated_share']:.1%} of the calls were cut, the success was "
        f"{cell['success']:.1%} against the best {best:.1%}, and a trial cost "
        f"{cell['tokens']:.0f} tokens"
    )


def _mean(rows: list[dict[str, Any]], metric: str) -> float:
    """The mean of a metric over a set of rows."""
    if not rows:
        return 0.0
    return sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)
