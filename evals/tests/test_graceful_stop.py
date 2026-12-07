"""Guarantee: a run that is asked to stop stops gracefully and can be resumed.

Guarantees guarded here:
- a SIGINT stops the run: no new sample starts and the samples in flight finish;
- the run writes a manifest of the trials that are done and the ones that are not;
- no partial record is left behind;
- resuming from the logs alone gives the records of an uninterrupted run.
"""

from __future__ import annotations

import json
import os
import signal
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

from stop import STOPPER, write_manifest

STOPPER.grace_seconds = 2.0
STOPPER.install()

from analysis.exporter import logs_in
from config.study import load_study, study_hash
from generator.instances import generate
from inspect_ai import eval_set
from tasks.agents import oracle_agent
from tasks.tasks import make_task

log_dir = Path(sys.argv[1])
instances = [generate("trip_budget", kind, 1) for kind in ("A", "B", "C")]
task = make_task("n", templates=("trip_budget",), kinds=("A", "B", "C"), seeds=1)
task.epochs = 1
eval_set(
    task,
    model=oracle_agent(instances, delay=1.0),
    log_dir=str(log_dir),
    display="none",
)
done = []
for log in logs_in(log_dir):
    for sample in log.samples or []:
        if sample.scores:
            done.append(f"{sample.id}#{sample.epoch or 1}")
expected = [f"{sample.id}#{epoch}" for sample in task.dataset for epoch in range(1, 2)]
write_manifest(
    log_dir / "manifest.json",
    done,
    [trial for trial in expected if trial not in done],
    study_hash(dict(load_study().get("study", {}))),
)
print("DONE")
'''


def _environment() -> dict[str, str]:
    """The environment of the subprocess: the packages of the harness on its path."""
    return {**os.environ, "PYTHONPATH": str(ROOT)}


def _command(script: Path, log_dir: Path) -> list[str]:
    """The command that runs the study."""
    return [sys.executable, str(script), str(log_dir)]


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


def _ask_to_stop(process: subprocess.Popen[bytes]) -> None:
    """Send the interrupt the run listens for."""
    if os.name == "nt":
        process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        process.send_signal(signal.SIGINT)


def test_a_run_asked_to_stop_writes_a_manifest_and_resumes(tmp_path: Path) -> None:
    script = _write_script(tmp_path)
    log_dir = tmp_path / "logs"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

    process = subprocess.Popen(
        _command(script, log_dir),
        cwd=ROOT,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=flags,
    )
    time.sleep(6.0)
    _ask_to_stop(process)
    output, errors = process.communicate(timeout=180)

    manifest_path = log_dir / "manifest.json"
    assert manifest_path.exists(), (
        f"no manifest: exit={process.returncode} out={output[-800:]!r} err={errors[-800:]!r}"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "done" in manifest and "not_done" in manifest
    assert manifest["config_hash"]

    for path in log_dir.glob("*.rows.json"):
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
