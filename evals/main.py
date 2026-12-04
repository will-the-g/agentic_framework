"""The runner: the study, one condition at a time, with a log directory.

The logs live under `evals/runs/logs`, so a run that is stopped can be resumed at
the sample boundary: Inspect writes one log per run and keeps the samples it has
already done.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from inspect_ai import EvalLog, eval_set

from analysis.exporter import rows_from_log, write_rows
from config.env import load_env, log_dir
from config.study import load_study, study_hash
from tasks.tasks import tasks

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def run(
    conditions: tuple[str, ...],
    model: str,
    log_path: Path,
    seeds: int | None = None,
) -> list[EvalLog]:
    """Run the conditions of the study and write the rows of every log."""
    study = load_study()
    settings = dict(study.get("study", {}))
    if seeds is not None:
        settings["seeds"] = seeds
    logs = eval_set(
        tasks=tasks(conditions, seeds=seeds or int(settings.get("seeds", 2))),
        model=model,
        log_dir=str(log_path),
        display="none",
    )
    for log in logs:
        rows = rows_from_log(log)
        write_rows(rows, log_path / f"{log.eval.task}.rows.json")
    _manifest(log_path, settings, model, logs)
    return logs


def _manifest(log_path: Path, settings: dict[str, Any], model: str, logs: list[EvalLog]) -> None:
    """The manifest of the run: the settings, their hash and what was run."""
    manifest = {
        "settings": settings,
        "settings_hash": study_hash(settings),
        "model": model,
        "tasks": [log.eval.task for log in logs],
    }
    log_path.mkdir(parents=True, exist_ok=True)
    (log_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def main() -> None:
    """Run the study from the command line."""
    parser = argparse.ArgumentParser(description="Run the state kernel eval.")
    parser.add_argument("--conditions", nargs="*", default=["n", "t", "k"])
    parser.add_argument("--model", default="mockllm/scripted")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--log-dir", default=None)
    args = parser.parse_args()
    load_env()
    target = Path(args.log_dir) if args.log_dir else log_dir()
    run(tuple(args.conditions), args.model, target, args.seeds)


if __name__ == "__main__":
    main()
