"""The report of the iteration loop: the rounds, the changes and the curves.

The report reads the logs of the rounds and the log of the changes, and writes
what the study wants to read: the changes and what they moved, the learning
curve of every condition on the train instances and on the validation ones, the
failure taxonomy before and after, the rates the gate asks about, the paired
differences with their clustered intervals, and the power of the design.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analysis.exporter import logs_in, rows_from_log
from analysis.gates import conditions_of, gates, summary
from analysis.infra import counted, latest
from analysis.power import needed_instances
from analysis.stage_report import BUDGETS
from analysis.stats import paired_difference

LOGS = Path(__file__).resolve().parents[1] / "runs" / "logs"
CHANGES = Path(__file__).resolve().parents[1] / "runs" / "iteration_log.json"
PAIRS = (("k", "t"), ("s", "t"), ("k", "s"), ("k", "k-"), ("k", "p"))
EFFECTS = (0.10, 0.15)
POWER = 0.90
ROUNDS = (1, 2, 3)


def rows_of(path: Path) -> list[dict[str, Any]]:
    """The rows of the logs of a run, from every chunk of it: the last attempt."""
    rows: list[dict[str, Any]] = []
    for chunk in sorted(path.glob("chunk-*")):
        for log in logs_in(chunk):
            rows.extend(rows_from_log(log))
    for log in logs_in(path):
        rows.extend(rows_from_log(log))
    return latest(rows)


def round_rows(round: int, condition: str, label: str) -> list[dict[str, Any]]:
    """The rows of the train or the validation instances of a round of a condition."""
    if round == 0:
        stage = "round0-train" if label == "train" else "round0-validation"
        rows = rows_of(LOGS / stage)
    else:
        rows = rows_of(LOGS / f"round-{round}" / condition / label)
    return [row for row in rows if str(row.get("condition", "")) == condition]


def changes() -> list[dict[str, Any]]:
    """The changes that have been logged."""
    if not CHANGES.exists():
        return []
    return list(json.loads(CHANGES.read_text(encoding="utf-8")))


def change_table() -> str:
    """The changes by round: what moved them and what they did."""
    lines = [
        "| condition | round | the transcripts that motivated it | the change | the validation "
        "before | the validation after |",
        "|---|---|---|---|---|---|",
    ]
    for entry in changes():
        transcripts = ", ".join(str(name) for name in entry.get("transcripts", []))
        lines.append(
            f"| {entry.get('condition', '')} | {entry.get('round', '')} | {transcripts} | "
            f"`{entry.get('diff', '')}` | {float(entry.get('validation_before', 0.0)):.1%} | "
            f"{float(entry.get('validation_after', 0.0)):.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


def learning_curves(conditions: tuple[str, ...]) -> str:
    """The success of every condition, on the train and the validation instances."""
    lines = [
        "| condition | round | train | validation | the gap | the change of the validation |",
        "|---|---|---|---|---|---|",
    ]
    for condition in conditions:
        previous = None
        for round in (0, *ROUNDS):
            train = round_rows(round, condition, "train")
            validation = round_rows(round, condition, "validation")
            if not train and not validation:
                continue
            train_rate = _mean(train, "success")
            validation_rate = _mean(validation, "success")
            moved = (
                "the first round"
                if previous is None
                else f"{validation_rate - previous:+.1%}"
            )
            previous = validation_rate
            lines.append(
                f"| {condition} | {round} | {train_rate:.1%} | {validation_rate:.1%} | "
                f"{train_rate - validation_rate:+.1%} | {moved} |"
            )
    lines.append("")
    return "\n".join(lines)


def cost_table(conditions: tuple[str, ...], round: int = 0) -> str:
    """The cost of the trials of every condition: the tokens, the calls and the failures."""
    lines = [
        "| condition | trials | tokens per trial | tokens per success | calls per trial "
        "| infrastructure errors | guard hits | the trials that answered nothing |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for condition in conditions:
        rows = round_rows(round, condition, "train")
        if not rows:
            continue
        kept = counted(rows)
        tokens = sum(int(row.get("billed", 0)) for row in kept)
        successes = sum(int(row.get("success", 0)) for row in kept)
        calls = sum(int(row.get("calls", 0)) for row in kept)
        lines.append(
            f"| {condition} | {len(kept)} | {tokens / len(kept):.0f} | "
            f"{(tokens / successes if successes else 0):.0f} | {calls / len(kept):.1f} | "
            f"{sum(1 for row in rows if row.get('outcome') == 'infrastructure_error')} | "
            f"{sum(1 for row in rows if row.get('hit_guard'))} | "
            f"{sum(1 for row in rows if not row.get('submitted'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def kind_table(rows: list[dict[str, Any]]) -> str:
    """The success of every condition, by kind of task."""
    kinds = ("A", "B", "C", "D", "E")
    lines = ["| condition | " + " | ".join(f"kind {kind}" for kind in kinds) + " |"]
    lines.append("|---" * (len(kinds) + 1) + "|")
    for condition in conditions_of(rows):
        own = [row for row in counted(rows) if str(row.get("condition", "")) == condition]
        cells = [
            _share(own, lambda row, kind=kind: str(row.get("kind", "")) == kind) for kind in kinds
        ]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def depth_table(rows: list[dict[str, Any]]) -> str:
    """The success of every condition, by the depth of the chain."""
    depths = sorted({int(row.get("depth", 0)) for row in rows})
    lines = ["| condition | " + " | ".join(f"depth {depth}" for depth in depths) + " |"]
    lines.append("|---" * (len(depths) + 1) + "|")
    for condition in conditions_of(rows):
        own = [row for row in counted(rows) if str(row.get("condition", "")) == condition]
        cells = [
            _share(own, lambda row, depth=depth: int(row.get("depth", 0)) == depth)
            for depth in depths
        ]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def budget_table(rows: list[dict[str, Any]]) -> str:
    """The share of the trials that succeeded within a budget of calls."""
    lines = ["| condition | " + " | ".join(f"<= {budget} calls" for budget in BUDGETS) + " |"]
    lines.append("|---" * (len(BUDGETS) + 1) + "|")
    for condition in conditions_of(rows):
        own = [row for row in counted(rows) if str(row.get("condition", "")) == condition]
        cells = [
            _share(
                own,
                lambda row, budget=budget: int(row.get("success", 0)) == 1
                and int(row.get("calls", 0)) <= budget,
            )
            for budget in BUDGETS
        ]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def rejection_table(rows: list[dict[str, Any]], conditions: tuple[str, ...]) -> str:
    """The refusals of the kernel, by rule, for the conditions that keep a state."""
    lines = ["| condition | rule | the refusals | the share of the tool calls |"]
    lines.append("|---|---|---|---|")
    for condition in conditions:
        own = [row for row in counted(rows) if str(row.get("condition", "")) == condition]
        calls = sum(int(row.get("tool_calls", 0)) for row in own)
        rules: dict[str, int] = {}
        for row in own:
            for rule, count in dict(row.get("rules", {})).items():
                rules[rule] = rules.get(rule, 0) + int(count)
        if not rules:
            lines.append(f"| {condition} | (none) | 0 | 0.0% |")
            continue
        for rule, count in sorted(rules.items(), key=lambda item: -item[1]):
            share = count / calls if calls else 0.0
            lines.append(f"| {condition} | {rule} | {count} | {share:.1%} |")
    lines.append("")
    return "\n".join(lines)


def difference_table(rows: list[dict[str, Any]]) -> str:
    """The paired differences the study asks about, with their clustered intervals."""
    lines = [
        "Exploratory: the rounds of a study that has not finished are not the intervals",
        "of a finished study.",
        "",
        "| comparison | metric | difference | 95% interval | instances | templates |",
        "|---|---|---|---|---|---|",
    ]
    for left, right in PAIRS:
        for metric in ("success", "stale_use", "partial"):
            difference = paired_difference(
                _of_kinds(rows, left),
                _of_kinds(rows, right),
                metric,
            )
            lines.append(
                f"| {left} - {right} | {metric} | {difference.mean:+.3f} | "
                f"[{difference.low:+.3f}, {difference.high:+.3f}] | "
                f"{difference.instances} | {difference.templates} |"
            )
    lines.append("")
    return "\n".join(lines)


def power_table(rows: list[dict[str, Any]]) -> str:
    """The size the design needs, for the effects the study asks about.

    The power is computed on the real data of the run, over the templates of the
    library: the held-out set of the study has twenty-four templates, and the
    design is read over them.
    """
    lines = ["| comparison | effect | the instances the design needs | the power it reaches |"]
    lines.append("|---|---|---|---|")
    for left, right in (("k", "t"), ("s", "t"), ("k", "n")):
        for effect in EFFECTS:
            found = needed_instances(
                _of_kinds(rows, left),
                _of_kinds(rows, right),
                effect,
            )
            lines.append(
                f"| {left} - {right} | {effect:+.0%} | {found.instances} | {found.power:.0%} |"
            )
    lines.append("")
    lines.append(
        "The power of the analysis reaches 80% by construction; the size above is the "
        "one at which the interval of the difference leaves zero out.",
    )
    lines.append("")
    return "\n".join(lines)


def gates_section(rows: list[dict[str, Any]]) -> str:
    """The gates of the run."""
    return summary(gates(rows))


def overfitting_table(conditions: tuple[str, ...]) -> str:
    """The gap between the train instances and the validation ones, per condition.

    The gap of K is flagged when it is more than five points above the average of
    the baselines, which are the conditions that keep no state.
    """
    lines = [
        "| condition | train | validation | the gap |",
        "|---|---|---|---|",
    ]
    gaps: dict[str, float] = {}
    for condition in conditions:
        train = _mean(round_rows(0, condition, "train"), "success")
        validation = _mean(round_rows(0, condition, "validation"), "success")
        gaps[condition] = train - validation
        lines.append(f"| {condition} | {train:.1%} | {validation:.1%} | {gaps[condition]:+.1%} |")
    baselines = [gaps[name] for name in ("n", "t", "p", "s") if name in gaps]
    if baselines and "k" in gaps:
        average = sum(baselines) / len(baselines)
        flagged = gaps["k"] > average + 0.05
        lines.append("")
        lines.append(
            f"The gap of K is {gaps['k']:+.1%} and the average of the baselines is "
            f"{average:+.1%}: {'K is flagged' if flagged else 'K is not flagged'}."
        )
    lines.append("")
    return "\n".join(lines)


def transcripts_of(trial: str, root: Path | None = None) -> list[str]:
    """The transcript of one trial of a round, as text.

    The messages of a trial are read back from the log, with the attachments put
    in place, so that the transcript says what the model saw.
    """
    from inspect_ai.log import resolve_sample_attachments

    base = root if root is not None else LOGS
    lines: list[str] = []
    for path in sorted(base.rglob("*.eval")):
        for log in logs_in(path.parent):
            for sample in log.samples or []:
                if str(sample.id) != trial:
                    continue
                resolved = resolve_sample_attachments(sample, "full")
                for message in resolved.messages or []:
                    lines.append(_message_line(message))
    return lines


def _message_line(message: Any) -> str:
    """One message of a transcript, as text."""
    role = str(getattr(message, "role", "?"))
    content = str(getattr(message, "content", "") or "")
    calls = [
        f"{call.function}({json.dumps(call.arguments, sort_keys=True)[:200]})"
        for call in getattr(message, "tool_calls", None) or []
    ]
    text = content if content else ""
    if calls:
        text = (text + " " if text else "") + " ".join(calls)
    return f"- {role}: {text[:600]}"


def _of_kinds(rows: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    """The rows of a condition, on the kinds where a change matters."""
    return [
        row
        for row in counted(rows)
        if str(row.get("condition", "")) == condition
        and str(row.get("kind", "")) in ("A", "B", "C")
    ]


def _mean(rows: list[dict[str, Any]], metric: str) -> float:
    """The mean of a metric over a set of rows."""
    if not rows:
        return 0.0
    return sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)


def _share(rows: list[dict[str, Any]], keep: Any) -> str:
    """The share of the trials that pass a test, as text."""
    if not rows:
        return "-"
    kept = [row for row in rows if keep(row)]
    if not kept:
        return "-"
    return f"{sum(int(row.get('success', 0)) for row in kept) / len(kept):.0%}"
