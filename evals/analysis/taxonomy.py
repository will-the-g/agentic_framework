"""Offline: the taxonomy of the failures of a round, as a report.

The report is written to `runs/round0_failure_taxonomy.md`: the counts per
cause per condition, three example transcripts per cause, and the numbers behind
the reading.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from analysis.failures import CAUSES, Failure, failures_of, taxonomy
from analysis.readings import readings
from generator.grammar import changed_values, fact_values

REPORT = Path("runs/round0_failure_taxonomy.md")
STAGES = ("round0-train", "round0-validation")


def fresh_or_old(failure: Failure) -> str:
    """Whether the answer used the value from before the change or the new one."""
    if failure.answer is None or failure.spec is None:
        return "no answer"
    value = failure.value or 0.0
    old = readings(failure.spec, fact_values(failure.spec))
    new = readings(failure.spec, changed_values(failure.spec))
    for name, candidate in old.items():
        if abs(value - candidate) <= 0.01:
            if abs(new.get(name, 0.0) - candidate) > 0.01:
                return "the old value"
            return "the old value, but the reading does not move with it"
    for candidate in new.values():
        if abs(value - candidate) <= 0.01:
            return "the new value"
    return "neither value of any reading"


def _table(failures: list[Failure], title: str) -> list[str]:
    """The table of the causes, per condition."""
    return [f"### {title}", "", taxonomy(failures)]


def _examples(failures: list[Failure], cause: str, count: int = 3) -> list[str]:
    """The transcripts that show a cause."""
    own = [failure for failure in failures if failure.cause == cause]
    lines = [f"### {cause}", ""]
    if not own:
        lines.extend(["no trial.", ""])
        return lines
    for failure in own[:count]:
        lines.append(
            f"- `{failure.trial}` ({failure.template} {failure.kind}, {failure.condition}): "
            f"{failure.detail}. The value it used: {fresh_or_old(failure)}."
        )
        if failure.reasoning:
            lines.append(f"  - what it said: {' '.join(failure.reasoning.split())[:300]}")
    lines.append("")
    return lines


def _counts(failures: list[Failure]) -> dict[str, int]:
    """The number of failures per cause."""
    counts: Counter[str] = Counter()
    for failure in failures:
        counts[failure.cause] += 1
    return dict(counts)


def build(logs: Path, stages: tuple[str, ...] = STAGES) -> str:
    """The report of the failures of the stages."""
    halves = {stage: failures_of(logs / stage) for stage in stages}
    every = [failure for stage in stages for failure in halves[stage]]
    lines: list[str] = [
        "# The failures of round 0 on the kinds A to C",
        "",
        "Every failed trial of the train and the validation halves of round 0, on the",
        "three kinds where a change moves the answer, classified by what the transcript",
        "shows. The classifier is `analysis/failures.py`; the readings it compares an",
        "answer against are `analysis/readings.py`.",
        "",
        "## What the classifier does",
        "",
        "A cause is named only when the evidence shows it:",
        "",
        "- **a stale value was used** — the answer is the answer the world gives before",
        "  the change, or the answer it gives when the changes are applied in part.",
        "- **a derived value was not recomputed** — the answer is the answer of a chain",
        "  in which one step kept its value from before the change.",
        "- **the task was read differently** — the answer is another quantity the facts",
        "  of the task hold: the sum of the amounts rather than the sum of the products,",
        "  the deadline less the sum rather than the largest offset.",
        "- **the arithmetic is wrong** — the answer is none of those, and the model's own",
        "  reasoning shows the arithmetic it did.",
        "- **the answer had the wrong shape** — the answer does not carry the fields the",
        "  task asks for.",
        "- **a tool was misused** — the value was right and the world was not left as the",
        "  task wants it.",
        "- **the model gave up or answered nothing** — no answer was handed in.",
        "- **a guard cut the trial** — the runaway guard ended it.",
        "",
        "## The counts",
        "",
    ]
    for stage in stages:
        failures = halves[stage]
        lines.extend(_table(failures, f"The {stage} half: {len(failures)} failures"))
    lines.extend(
        [
            "## The value the failures used",
            "",
            "The question the study asks is whether the failure is a stale value. The",
            "table says which value of the changed fact each failure used.",
            "",
            "| half | the new value | the old value | neither value of any reading | no answer |",
            "|---|---|---|---|---|",
        ]
    )
    for stage in stages:
        counts = Counter(fresh_or_old(failure) for failure in halves[stage])
        lines.append(
            f"| {stage} | {counts.get('the new value', 0)} | {counts.get('the old value', 0)} | "
            f"{counts.get('neither value of any reading', 0)} | {counts.get('no answer', 0)} |"
        )
    lines.extend(["", "## The examples", ""])
    for cause in CAUSES:
        lines.extend(_examples(every, cause))
    lines.extend(
        [
            "## The cause of every failure",
            "",
            "| trial | template | kind | condition | cause | detail |",
            "|---|---|---|---|---|---|",
        ]
    )
    for failure in sorted(every, key=lambda item: (item.condition, item.template, item.trial)):
        lines.append(
            f"| `{failure.trial}` | {failure.template} | {failure.kind} | {failure.condition} | "
            f"{failure.cause} | {failure.detail} |"
        )
    lines.append("")
    return "\n".join(lines)


def write(logs: Path, target: Path = REPORT, stages: tuple[str, ...] = STAGES) -> Path:
    """Write the report and say where it went."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build(logs, stages), encoding="utf-8")
    return target


def main() -> None:
    """Write the report of the failures of round 0."""
    logs = Path("runs/logs")
    print(f"wrote {write(logs)}")


if __name__ == "__main__":
    main()
