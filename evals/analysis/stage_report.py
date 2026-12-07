"""The report of a stage of the baseline: what a live run measured.

The tables are the ones the study is read with: the outcome of every condition,
the refusals the kernel made and by which rule, the same numbers by kind and by
chain depth, the success a budget of calls buys, the paired differences the study
asks about, and the gates of the run.
"""

from __future__ import annotations

from typing import Any

from analysis.gates import conditions_of, gates, summary
from analysis.infra import counted, failures, note
from analysis.stats import paired_difference
from analysis.tokens import (
    OUTPUT_LIMIT,
    estimate_rows,
    growth_table,
    limit_table,
    over_limit,
    prediction,
    throughput,
    token_table,
    written,
)

BUDGETS = (4, 8, 12, 16, 20, 25)
STATE_CONDITIONS = ("k", "k-", "s")
PAIRS = (("k", "t"), ("s", "t"))


def token_section(rows: list[dict[str, Any]]) -> str:
    """The token accounting of a stage: what it cost and what made it cost that."""
    over = over_limit(rows)
    written_tokens = written(rows)
    parts = [
        "## The tokens",
        "",
        "The reasoning is inside the completion the provider counts, so the total of a",
        "call is the prompt and the completion, and the reasoning is a part of the",
        "completion and not a part on top of it.",
        "",
        token_table(rows),
        "",
        "### The growth of the prompt",
        "",
        "The prompt of a call is the whole history the provider was sent, so the growth",
        "of the prompt is the growth of the history and of the state message.",
        "",
        growth_table(rows),
        "",
        "### The output limit",
        "",
        limit_table(rows),
        "",
        f"The study names a limit of {OUTPUT_LIMIT} output tokens a call. The calls that",
        f"wrote past it wrote {over} tokens over it, which is "
        f"{over / written_tokens:.0%} of everything the calls wrote."
        if written_tokens
        else "The study names a limit of 4096 output tokens a call. No call wrote past it.",
        "",
    ]
    return "\n".join(parts)


def prediction_section(rows: list[dict[str, Any]], trials: dict[str, int]) -> str:
    """What a run of the given trials would cost, at the throughput observed."""
    kept = estimate_rows(rows)
    per_minute = throughput(rows)
    forecast = prediction(kept, trials, per_minute)
    lines = [
        "## What the next run would cost",
        "",
        "The estimates come from the trials of this stage that measured the agent, and",
        "the hours from the throughput the run was observed to make its calls at.",
        "",
        "| trials | calls | tokens billed | hours |",
        "|---|---|---|---|",
        f"| {sum(trials.values())} | {forecast['calls']:.0f} | {forecast['tokens']:.0f} | "
        f"{forecast['hours']:.1f} |",
        "",
        f"The run made {per_minute:.1f} calls a minute over the chunks that a guard did",
        "not cut.",
        "",
    ]
    return "\n".join(lines)


def baseline_report(
    stages: dict[str, list[dict[str, Any]]], planned: str = ""
) -> str:
    """The report of a whole baseline: every stage, the plan and the differences."""
    parts = [
        "# Round 0: the train baseline",
        "",
        "MiniMax, the OpenAI-compatible endpoint, the shared tool shape. Round 0 is a",
        "measurement: no prompt, tool or condition was changed while it ran.",
        "",
    ]
    for name, rows in stages.items():
        if not rows:
            continue
        parts.extend([stage_report(rows, f"Stage {name}"), ""])
    if planned:
        parts.extend(["## The plan against what it cost", "", planned, ""])
    return "\n".join(parts)


def long_track_report(rows: list[dict[str, Any]]) -> str:
    """The report of the long track check: the window, the summaries and the cost."""
    lines = [
        "| condition | trials | summary calls | calls per run | tokens per run | success "
        "| first use | event | old value out of view |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for condition in conditions_of(rows):
        own = counted(rows, condition)
        lines.append(
            "| {name} | {trials} | {summaries} | {calls:.1f} "
            "| {tokens:.0f} | {success:.0%} | {first} | {event} | {out} |".format(
                name=condition,
                trials=len(own),
                summaries=sum(int(row.get("summary_calls", 0)) for row in own),
                calls=_mean(own, "calls"),
                tokens=_mean(own, "total"),
                success=_mean(own, "success"),
                first=_turns(own, "long_first_use"),
                event=_turns(own, "long_event_turn"),
                out=_turns(own, "long_out_of_view"),
            )
        )
    return "\n".join(lines)


def _turns(rows: list[dict[str, Any]], metric: str) -> str:
    """The turns of a set of trials, as a count of the trials that had one."""
    held = sum(1 for row in rows if int(row.get(metric, 0) or 0) > 0)
    return f"{held}/{len(rows)}" if rows else "-"


def stage_report(rows: list[dict[str, Any]], name: str) -> str:
    """The report of a stage, as markdown."""
    parts = [
        f"## {name}",
        "",
        condition_table(rows),
        "",
        note(rows),
        "",
        refusals_table(rows),
        "",
        kind_table(rows),
        "",
        depth_table(rows),
        "",
        budget_table(rows),
        "",
        difference_table(rows),
        "",
        token_section(rows),
        "",
        "## The gates",
        "",
        summary(gates(rows)),
        "",
    ]
    return "\n".join(parts)


def condition_table(rows: list[dict[str, Any]]) -> str:
    """The outcome of every condition of the run."""
    lines = [
        "| condition | trials | success | stale use (A-C) | over-invalidation (E) | malformed "
        "| world refusals | tokens per run | tokens per success | calls per run | guard hits "
        "| wall time | event on time | premature | infrastructure errors |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for condition in conditions_of(rows):
        own = counted(rows, condition)
        calls = sum(int(row.get("tool_calls", 0)) for row in own)
        refused = sum(int(row.get("refused", 0)) for row in own)
        changed = [row for row in own if str(row.get("kind", "")) in ("A", "B", "C")]
        irrelevant = [row for row in own if str(row.get("kind", "")) == "E"]
        successes = sum(int(row.get("success", 0)) for row in own)
        tokens = sum(int(row.get("billed", 0)) for row in own)
        lines.append(
            "| {name} | {trials} | {success:.1%} | {stale:.1%} | {over:.1%} "
            "| {malformed:.1%} | {world} | {tokens:.0f} | {per_success:.0f} | {calls:.1f} "
            "| {guard} | {wall:.1f} | {on_time} | {premature} | {infra} |".format(
                name=condition,
                trials=len(own),
                success=_mean(own, "success"),
                stale=_mean(changed, "stale_use"),
                over=_mean(irrelevant, "over_invalidation"),
                malformed=refused / calls if calls else 0.0,
                world=sum(int(row.get("world_refusals", 0)) for row in own),
                tokens=tokens / len(own) if own else 0.0,
                per_success=(tokens / successes) if successes else 0.0,
                calls=_mean(own, "calls"),
                guard=sum(1 for row in own if row.get("hit_guard")),
                wall=_mean(own, "wall_time"),
                on_time=_share(own, "on_time"),
                premature=sum(1 for row in own if int(row.get("premature", 0))),
                infra=failures(rows, condition),
            )
        )
    return "\n".join(lines)


def refusals_table(rows: list[dict[str, Any]]) -> str:
    """The rules the kernel refused a call by, for the conditions that keep a state."""
    lines = ["| condition | rule | refusals |", "|---|---|---|"]
    for condition in conditions_of(rows):
        if condition not in STATE_CONDITIONS:
            continue
        rules: dict[str, int] = {}
        for row in counted(rows, condition):
            for rule, count in dict(row.get("rules", {})).items():
                rules[rule] = rules.get(rule, 0) + int(count)
        if not rules:
            lines.append(f"| {condition} | (none) | 0 |")
            continue
        for rule, count in sorted(rules.items(), key=lambda item: -item[1]):
            lines.append(f"| {condition} | {rule} | {count} |")
    return "\n".join(lines)


def kind_table(rows: list[dict[str, Any]]) -> str:
    """The success of every condition, by kind of task."""
    lines = ["| condition | " + " | ".join(f"kind {kind}" for kind in "ABCDE") + " |"]
    lines.append("|---" * 6 + "|")
    for condition in conditions_of(rows):
        own = counted(rows, condition)
        cells = [
            _share_of(own, lambda row, kind=kind: str(row.get("kind", "")) == kind)
            for kind in "ABCDE"
        ]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def depth_table(rows: list[dict[str, Any]]) -> str:
    """The success of every condition, by the depth of the chain."""
    depths = sorted({int(row.get("depth", 0)) for row in rows})
    lines = ["| condition | " + " | ".join(f"depth {depth}" for depth in depths) + " |"]
    lines.append("|---" * (len(depths) + 1) + "|")
    for condition in conditions_of(rows):
        own = counted(rows, condition)
        cells = [
            _share_of(own, lambda row, depth=depth: int(row.get("depth", 0)) == depth)
            for depth in depths
        ]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def budget_table(rows: list[dict[str, Any]]) -> str:
    """The share of the trials that succeeded within a budget of calls."""
    lines = ["| condition | " + " | ".join(f"<= {budget} calls" for budget in BUDGETS) + " |"]
    lines.append("|---" * (len(BUDGETS) + 1) + "|")
    for condition in conditions_of(rows):
        own = counted(rows, condition)
        cells = [
            _share_of(
                own,
                lambda row, budget=budget: int(row.get("success", 0)) == 1
                and int(row.get("calls", 0)) <= budget,
            )
            for budget in BUDGETS
        ]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def difference_table(rows: list[dict[str, Any]]) -> str:
    """The differences the study asks about, on the kinds where a change matters."""
    lines = [
        "Exploratory: the iteration of the study has not started, so the intervals are",
        "the ones of one round and not of a finished study.",
        "",
        "| comparison | metric | difference | 95% interval | instances | templates |",
        "|---|---|---|---|---|---|",
    ]
    for left, right in PAIRS:
        for metric in ("success", "stale_use", "partial"):
            difference = paired_difference(
                _of(counted(rows), left, kinds=("A", "B", "C")),
                _of(counted(rows), right, kinds=("A", "B", "C")),
                metric=metric,
            )
            lines.append(
                f"| {left} - {right} | {metric} | {difference.mean:+.3f} | "
                f"[{difference.low:+.3f}, {difference.high:+.3f}] | "
                f"{difference.instances} | {difference.templates} |"
            )
    return "\n".join(lines)


def _of(
    rows: list[dict[str, Any]], condition: str, kinds: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    """The rows of one condition, and of some kinds when they are asked for."""
    own = [row for row in rows if str(row.get("condition", "")) == condition]
    if kinds:
        own = [row for row in own if str(row.get("kind", "")) in kinds]
    return own


def _mean(rows: list[dict[str, Any]], metric: str) -> float:
    """The mean of a metric over a set of rows."""
    if not rows:
        return 0.0
    return sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)


def _share(rows: list[dict[str, Any]], metric: str) -> str:
    """The share of the trials that hold a flag, as text."""
    if not rows:
        return "-"
    held = sum(1 for row in rows if row.get(metric) is True)
    return f"{held / len(rows):.0%}"


def _share_of(rows: list[dict[str, Any]], keep: Any) -> str:
    """The share of the trials that pass a test, as text."""
    if not rows:
        return "-"
    kept = [row for row in rows if keep(row)]
    if not kept:
        return "-"
    return f"{sum(int(row.get('success', 0)) for row in kept) / len(kept):.0%}"
