"""The runner: the study, one condition at a time, with a log directory.

The logs live under `evals/runs/logs`, so a run that is stopped can be resumed at
the sample boundary: Inspect writes one log per run and keeps the samples it has
already done. A SIGINT asks the run to stop gracefully: the samples that are in
flight finish, and the run writes a manifest of the trials that are done and the
ones that are not.

After the run the runner writes the rows of every log, the report of the run,
the gates it held or missed, and one line in the iteration log.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import EvalLog

from analysis.exporter import logs_in, rows_from_log, write_rows
from analysis.iterations import ITERATIONS, append, entry
from analysis.report import report
from config.env import load_env, log_dir
from config.study import load_study, study_hash
from generator.library import split_names
from stop import STOPPER, write_manifest
from tasks.tasks import SCRIPTED_MODELS, scripted_model, tasks

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def run(
    conditions: tuple[str, ...],
    model: str,
    log_path: Path,
    seeds: int | None = None,
    templates: tuple[str, ...] | None = None,
    kinds: tuple[str, ...] | None = None,
    window: int | None = None,
) -> list[EvalLog]:
    """Run the conditions of the study and write the rows of every log."""
    study = load_study()
    settings = dict(study.get("study", {}))
    if seeds is not None:
        settings["seeds"] = seeds
    if templates is not None:
        settings["templates"] = list(templates)
    if kinds is not None:
        settings["kinds"] = list(kinds)
    if window is not None:
        settings["limits"] = {**dict(settings.get("limits", {})), "truncation_window": window}
        os.environ["STATEKERNEL_WINDOW"] = str(window)
    built = tasks(
        conditions,
        templates=templates or tuple(settings.get("templates", ())),
        kinds=kinds or tuple(settings.get("kinds", ())),
        seeds=seeds or int(settings.get("seeds", 2)),
    )
    model_to_use = model
    if model in SCRIPTED_MODELS:
        model_to_use = scripted_model(model, list(built[0].dataset) if built else [])
    eval_set(
        tasks=built,
        model=model_to_use,
        log_dir=str(log_path),
        display="none",
        log_dir_allow_dirty=True,
    )
    logs = logs_in(log_path)
    for log in logs:
        rows = rows_from_log(log)
        write_rows(rows, log_path / f"{log.eval.task}.rows.json")
    _manifest(log_path, settings, model, logs)
    return logs


def _manifest(
    log_path: Path, settings: dict[str, Any], model: str, logs: list[EvalLog]
) -> dict[str, Any]:
    """The manifest of the run: the settings, their hash and the trials."""
    done: list[str] = []
    not_done: list[str] = []
    for log in logs:
        for sample in log.samples or []:
            trial = f"{sample.id}#{sample.epoch or 1}"
            if sample.scores:
                done.append(trial)
            else:
                not_done.append(trial)
    manifest = write_manifest(
        log_path / "manifest.json",
        done,
        not_done,
        study_hash(settings),
    )
    manifest["settings"] = settings
    manifest["model"] = model
    manifest["tasks"] = [log.eval.task for log in logs]
    (log_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def write_report(log_path: Path, model: str, conditions: tuple[str, ...]) -> str:
    """Write the report of the run and add the run to the iteration log."""
    rows = _rows_in(log_path)
    text = report(rows)
    (log_path / "report.md").write_text(text, encoding="utf-8")
    settings = dict(load_study().get("study", {}))
    line = entry(
        model=model,
        conditions=conditions,
        settings_hash=study_hash(settings),
        rows=rows,
        templates=tuple(settings.get("templates", ())),
        kinds=tuple(settings.get("kinds", ())),
    )
    append(ITERATIONS, line)
    return text


def _rows_in(log_path: Path) -> list[dict[str, Any]]:
    """The rows of every log of the run."""
    rows: list[dict[str, Any]] = []
    for path in sorted(log_path.glob("*.rows.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    return rows


def main() -> None:
    """Run the study from the command line."""
    parser = argparse.ArgumentParser(description="Run the state kernel eval.")
    parser.add_argument("--conditions", nargs="*", default=["n", "t", "k"])
    parser.add_argument("--model", default="mockllm/scripted")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--templates", nargs="*", default=None)
    parser.add_argument("--kinds", nargs="*", default=None)
    parser.add_argument("--split", default=None, help="a split of the library to run")
    parser.add_argument(
        "--window", type=int, default=None, help="the messages of the history to keep"
    )
    parser.add_argument("--long-track", action="store_true", help="run the long track")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    load_env()
    study = load_study()
    settings = dict(study.get("study", {}))
    STOPPER.grace_seconds = float(settings.get("grace_seconds", 60))
    STOPPER.install()
    target = Path(args.log_dir) if args.log_dir else log_dir()
    templates = tuple(args.templates) if args.templates else None
    if args.split:
        templates = split_names(args.split)
    kinds = tuple(args.kinds) if args.kinds else None
    window = args.window
    conditions = tuple(args.conditions)
    if args.long_track:
        track = dict(settings.get("long_track", {}))
        window = int(track.get("truncation_window", 0)) if window is None else window
        kinds = tuple(track.get("kinds", kinds or ()))
        conditions = tuple(track.get("conditions", conditions))
    if not args.report_only:
        run(
            conditions,
            args.model,
            target,
            args.seeds,
            templates,
            kinds,
            window,
        )
    text = write_report(target, args.model, conditions)
    print(text)


if __name__ == "__main__":
    main()
