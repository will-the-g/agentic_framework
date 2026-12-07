"""The iteration loop: the rounds of the study, the changes and the log of them.

One round of a condition is thirty fresh train instances and the forty
validation instances of the condition. The changes are proposed against the train
failures only, and they are logged with the transcripts that motivated them, the
hash of the change and the validation before and after.

    python -m iterate log-change --condition k --round 1 ...
    python -m iterate round --condition k --round 1
    python -m iterate parity
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from generator.grammar import KINDS
from generator.instances import Instance, generate
from generator.library import split_names

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "runs" / "logs"
RUNS = ROOT / "runs"
CHANGES = RUNS / "iteration_log.json"
TRAIN_INSTANCES = 30
VALIDATION_SEED = 1
SEED_BASE = 10
ROUND_KINDS = ("A", "B", "C", "D", "E")
PARITY_CONDITIONS = ("p", "s", "k")
PARITY_SPREAD = 0.10


def round_instances(round: int, count: int = TRAIN_INSTANCES) -> list[Instance]:
    """The fresh train instances of a round, stratified over the kinds and the depths.

    The seeds of a round are its own, so an instance of a round is not one of the
    instances of the round before it. The kinds, the chain depths and the
    templates are spread evenly over the instances.
    """
    templates = split_names("train")
    quotas = _depth_quotas(count)
    instances: list[Instance] = []
    for slot in range(count):
        kind = ROUND_KINDS[slot % len(ROUND_KINDS)]
        template = templates[slot % len(templates)]
        seed = _seed_for(template, kind, round, quotas)
        instances.append(generate(template, kind, seed))
    return instances


def _depth_quotas(count: int) -> dict[int, int]:
    """How many instances of each chain depth a round holds."""
    quotas = {1: 0, 2: 0, 3: 0}
    for index in range(count):
        quotas[index % 3 + 1] += 1
    return quotas


def _seed_for(template: str, kind: str, round: int, quotas: dict[int, int]) -> int:
    """The seed of an instance of a round, with the depth the round still owes.

    The depth of an instance is drawn from its seed and its kind, so the seeds are
    looked through until one gives a depth the round still owes.
    """
    base = SEED_BASE + round * 10
    best = base
    best_depth = 0
    for offset in range(20):
        seed = base + offset
        depth = generate(template, kind, seed).depth
        if quotas.get(depth, 0) > 0:
            quotas[depth] -= 1
            return seed
        if quotas.get(depth, 0) > quotas.get(best_depth, 0):
            best, best_depth = seed, depth
    if best_depth:
        quotas[best_depth] = max(0, quotas.get(best_depth, 0) - 1)
    return best


def validation_instances() -> list[Instance]:
    """The validation instances of the study: eight templates, five kinds, one seed."""
    return [
        generate(template, kind, VALIDATION_SEED)
        for template in split_names("validation")
        for kind in KINDS
    ]


def log_change(
    condition: str,
    round: int,
    transcripts: list[str],
    files: list[Path],
    validation_before: float,
    validation_after: float,
    note: str,
) -> dict[str, Any]:
    """Record a change of a condition, and write the log of the changes."""
    entries = _changes()
    entry = {
        "condition": condition,
        "round": round,
        "transcripts": transcripts,
        "diff": _diff_hash(files),
        "files": [str(path) for path in files],
        "validation_before": validation_before,
        "validation_after": validation_after,
        "note": note,
    }
    entries.append(entry)
    CHANGES.parent.mkdir(parents=True, exist_ok=True)
    CHANGES.write_text(json.dumps(entries, indent=2, sort_keys=True), encoding="utf-8")
    return entry


def _changes() -> list[dict[str, Any]]:
    """The changes that have been logged."""
    if not CHANGES.exists():
        return []
    return list(json.loads(CHANGES.read_text(encoding="utf-8")))


def _diff_hash(files: list[Path]) -> str:
    """The hash of the files a change touched."""
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return f"sha256:{digest.hexdigest()[:16]}"


def parity(spread: float = PARITY_SPREAD) -> tuple[bool, str]:
    """The parity of the instruction blocks of the conditions that hold a state.

    The blocks of P, S and K have to be of a size within a tenth of each other,
    so that the conditions are not measured with a different budget.
    """
    from conditions.builders import prompt_block

    sizes = {name: len(prompt_block(name)) for name in PARITY_CONDITIONS}
    smallest = min(sizes.values())
    biggest = max(sizes.values())
    spread = (biggest - smallest) / smallest if smallest else 0.0
    detail = ", ".join(f"{name}={size} chars" for name, size in sorted(sizes.items()))
    return spread <= spread_limit(spread), f"{detail}, the spread is {spread:.1%}"


def spread_limit(spread: float) -> float:
    """The spread of the instruction blocks the parity check allows."""
    return PARITY_SPREAD


def run_round(condition: str, round: int, model: str = "") -> dict[str, Any]:
    """The round of a condition: its train instances and the score of the validation.

    The train instances are fresh and the validation instances are the ones of the
    study, so the rounds of a condition are read against the same forty
    instances every time.
    """
    from inspect_ai import eval_set

    from live_baseline import CONCURRENCY, apply_config, model_name_of, model_string
    from tasks.tasks import instance_sample, mixed_task

    chosen = model or model_string()
    name = model_name_of(chosen) if isinstance(chosen, str) else "minimax"
    train = round_instances(round)
    validation = validation_instances()
    outcome: dict[str, Any] = {"condition": condition, "round": round}
    for label, instances in (("train", train), ("validation", validation)):
        samples = [instance_sample(instance, condition) for instance in instances]
        task = mixed_task(samples, 1)
        apply_config(task, CONCURRENCY[0], name)
        log_dir = LOGS / f"round-{round}" / condition / label
        eval_set(
            task,
            model=chosen,
            log_dir=str(log_dir),
            display="none",
            max_samples=len(samples),
            log_dir_allow_dirty=True,
        )
        rows = _rows(log_dir)
        outcome[label] = {
            "trials": len(rows),
            "success": _mean(rows, "success"),
            "stale_use": _mean(rows, "stale_use"),
            "failures": [str(row.get("trial_id", "")) for row in rows if not row.get("success")],
        }
    return outcome


def _rows(log_dir: Path) -> list[dict[str, Any]]:
    """The rows of the logs of a run."""
    from analysis.exporter import rows_from_log

    rows: list[dict[str, Any]] = []
    for path in sorted(log_dir.glob("*.eval")):
        rows.extend(rows_from_log(path))
    return rows


def _mean(rows: list[dict[str, Any]], metric: str) -> float:
    """The mean of a metric over a set of rows."""
    if not rows:
        return 0.0
    return sum(float(row.get(metric, 0.0)) for row in rows) / len(rows)


def report(conditions: tuple[str, ...] = ("n", "t", "p", "s", "k", "k-")) -> str:
    """The report of the iteration loop: the rounds, the changes and the curves."""
    from analysis import failure_modes, iteration

    baseline = iteration.round_rows(0, "n", "train")
    parts = [
        "# The iteration loop",
        "",
        "MiniMax, the OpenAI-compatible endpoint, the shared tool shape. The rounds",
        "are three per condition, and the changes are logged with the transcripts",
        "that motivated them.",
        "",
        "## The changes by round",
        "",
        iteration.change_table(),
        "## The learning curves",
        "",
        iteration.learning_curves(conditions),
        "## The cost of the trials",
        "",
        iteration.cost_table(conditions),
        "## The gap between the train and the validation instances",
        "",
        iteration.overfitting_table(conditions),
        "## The success by kind",
        "",
        iteration.kind_table(baseline),
        "## The success by depth",
        "",
        iteration.depth_table(baseline),
        "## The success within a budget of calls",
        "",
        iteration.budget_table(baseline),
        "## The refusals of the kernel, by rule",
        "",
        iteration.rejection_table(baseline, ("k", "k-", "s")),
        "## The failure modes of the model with the tool",
        "",
        failure_modes.taxonomy(baseline),
        "## The paired differences",
        "",
        iteration.difference_table(baseline),
        "## The power of the design",
        "",
        iteration.power_table(baseline),
        "## The gates",
        "",
        iteration.gates_section(baseline),
    ]
    return "\n".join(parts)


def failure_modes_report(
    conditions: tuple[str, ...] = ("k", "k-", "s"), round: int = 0
) -> str:
    """The file of the failure modes: what the model gets wrong with the tool."""
    from analysis import failure_modes, iteration

    rows = iteration.round_rows(round, "k", "train")
    text = "\n".join(
        [
            "# The failure modes of the model with the tool",
            "",
            "Every refusal of the kernel, by the operation that was refused and by the",
            "rule it was refused by, and how it is read: a mistake of the model, or a",
            "defect of the kernel.",
            "",
            failure_modes.taxonomy(rows, conditions),
        ]
    )
    target = RUNS / "kernel_failure_modes.md"
    target.write_text(text, encoding="utf-8")
    return text


def failures(condition: str, round: int, label: str = "train", limit: int = 10) -> str:
    """The train failures of a round: the transcript of every trial that failed.

    The transcript is what the editor of a condition is given: the messages, the
    tool calls it made, the calls the kernel refused and the answer it handed in.
    """
    from analysis.iteration import round_rows

    rows = [row for row in round_rows(round, condition, label) if not row.get("success")]
    lines = [
        f"# The failures of the condition {condition}, round {round}, on the {label} instances",
        "",
        f"{len(rows)} of the trials failed.",
        "",
    ]
    for row in rows[:limit]:
        lines.extend(_transcript(row))
        lines.append("")
    return "\n".join(lines)


def _transcript(row: dict[str, Any]) -> list[str]:
    """The transcript of one failed trial, read back from the log."""
    from analysis.iteration import transcripts_of

    trial = str(row.get("trial_id", ""))
    lines = [
        f"## {trial} ({row.get('template', '')} {row.get('kind', '')})",
        "",
        f"- the outcome: {row.get('outcome', '')}",
        f"- the refusals of the kernel: {dict(row.get('rules', {})) or 'none'}",
        f"- the answer it handed in: {row.get('submission', 'nothing')}",
        f"- the turns: {row.get('turns', 0)}",
        "",
    ]
    lines.extend(transcripts_of(trial))
    return lines


def main() -> None:
    """Run the iteration loop from the command line."""
    parser = argparse.ArgumentParser(description="The iteration loop of the study.")
    parser.add_argument(
        "command",
        choices=("log-change", "parity", "instances", "round", "report", "failures"),
    )
    parser.add_argument("--condition", default="")
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--model", default="")
    parser.add_argument("--transcripts", default="")
    parser.add_argument("--files", nargs="*", default=[])
    parser.add_argument("--validation-before", type=float, default=0.0)
    parser.add_argument("--validation-after", type=float, default=0.0)
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if args.command == "log-change":
        entry = log_change(
            args.condition,
            args.round,
            [name for name in args.transcripts.split(",") if name],
            [Path(name) for name in args.files],
            args.validation_before,
            args.validation_after,
            args.note,
        )
        print(json.dumps(entry, indent=2, sort_keys=True))
        return
    if args.command == "parity":
        passed, detail = parity()
        print(f"{'pass' if passed else 'FAIL'}: {detail}")
        return
    if args.command == "round":
        print(json.dumps(run_round(args.condition, args.round, args.model), indent=2))
        return
    if args.command == "report":
        text = report()
        target = RUNS / "iteration_report.md"
        target.write_text(text, encoding="utf-8")
        print(f"wrote {target}")
        print(failure_modes_report())
        print(f"wrote {RUNS / 'kernel_failure_modes.md'}")
        return
    if args.command == "failures":
        text = failures(args.condition, args.round)
        target = RUNS / f"failures_{args.condition}_round{args.round}.md"
        target.write_text(text, encoding="utf-8")
        print(f"wrote {target}")
        return
    for instance in round_instances(args.round):
        print(instance.spec.template, instance.spec.kind, instance.depth, instance.hash[:8])


if __name__ == "__main__":
    main()
