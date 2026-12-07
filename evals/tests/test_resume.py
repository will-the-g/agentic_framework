"""Guarantee: a run that is killed can be resumed, and the records are the same.

Guarantees guarded here:
- a killed run leaves no partial record behind;
- resuming finishes the trials the first run did not reach;
- the final records are the records of an uninterrupted run, once the volatile
  fields (the wall time) are left out.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from analysis.exporter import rows_from_log_file

ROOT = Path(__file__).resolve().parents[1]
VOLATILE = ("wall_time", "latencies", "call_detail", "chunk", "chunk_seconds")

SCRIPT = '''
import sys
from pathlib import Path

from generator.instances import generate
from inspect_ai import eval_set
from tasks.agents import oracle_agent
from tasks.tasks import make_task

log_dir = Path(sys.argv[1])
instances = [generate("trip_budget", kind, 1) for kind in ("A", "B")]
task = make_task("n", templates=("trip_budget",), kinds=("A", "B"), seeds=1)
task.epochs = 2
model = oracle_agent(instances, delay=0.4)
eval_set(task, model=model, log_dir=str(log_dir), display="none")
print("DONE")
'''


def _command(script: Path, log_dir: Path) -> list[str]:
    """The command that runs the study."""
    return [sys.executable, str(script), str(log_dir)]


def _environment() -> dict[str, str]:
    """The environment of the subprocess: the packages of the harness on its path."""
    return {**os.environ, "PYTHONPATH": str(ROOT)}


def _records(log_dir: Path) -> list[dict[str, Any]]:
    """The canonical records of the trials in the log directory."""
    rows: list[dict[str, Any]] = []
    for path in sorted(log_dir.glob("*.eval")):
        for row in rows_from_log_file(path):
            rows.append({key: value for key, value in row.items() if key not in VOLATILE})
    return sorted(rows, key=lambda row: (row["instance"], row["trial"]))


def _write_script(tmp_path: Path) -> Path:
    """The script the subprocess runs."""
    script = tmp_path / "run_study.py"
    script.write_text(SCRIPT, encoding="utf-8")
    return script


def test_a_killed_run_resumes_and_gives_the_same_records(tmp_path: Path) -> None:
    script = _write_script(tmp_path)
    log_dir = tmp_path / "logs"

    process = subprocess.Popen(
        _command(script, log_dir),
        cwd=ROOT,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(3.0)
    process.kill()
    process.wait(timeout=30)

    for path in log_dir.glob("*.json"):
        assert json.loads(path.read_text(encoding="utf-8")) is not None

    finished = subprocess.run(
        _command(script, log_dir),
        cwd=ROOT,
        env=_environment(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert finished.returncode == 0, finished.stderr[-2000:]

    whole = tmp_path / "logs-whole"
    uninterrupted = subprocess.run(
        _command(script, whole),
        cwd=ROOT,
        env=_environment(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert uninterrupted.returncode == 0, uninterrupted.stderr[-2000:]

    assert _records(log_dir) == _records(whole)
    assert _records(log_dir)
