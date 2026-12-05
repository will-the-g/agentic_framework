"""The iteration log: what every run of the study found, one line at a time.

The log is the record of the study as it was made: the settings that produced a
run, the numbers it gave, and the gates it held or missed. It is written after
every run, so a run that is stopped still leaves a line behind.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from analysis.gates import gates

ITERATIONS = Path(__file__).resolve().parent.parent / "runs" / "iterations.jsonl"


def entry(
    model: str,
    conditions: tuple[str, ...],
    settings_hash: str,
    rows: list[dict[str, Any]],
    templates: tuple[str, ...] = (),
    kinds: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The line one run leaves in the log."""
    return {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": model,
        "conditions": list(conditions),
        "templates": list(templates),
        "kinds": list(kinds),
        "settings": settings_hash,
        "trials": len(rows),
        "numbers": numbers(rows),
        "gates": [
            {"gate": gate.name, "passed": gate.passed, "detail": gate.detail}
            for gate in gates(rows)
        ],
    }


def numbers(rows: list[dict[str, Any]]) -> dict[str, float]:
    """The headline numbers of a run: the rates and the cost of a trial."""
    if not rows:
        return {}
    calls = sum(int(row.get("tool_calls", 0)) for row in rows)
    refused = sum(int(row.get("refused", 0)) for row in rows)
    return {
        "success": sum(float(row.get("success", 0.0)) for row in rows) / len(rows),
        "stale_use": sum(float(row.get("stale_use", 0.0)) for row in rows) / len(rows),
        "over_invalidation": sum(
            float(row.get("over_invalidation", 0.0)) for row in rows
        )
        / len(rows),
        "partial": sum(float(row.get("partial", 0.0)) for row in rows) / len(rows),
        "calls": sum(float(row.get("calls", 0.0)) for row in rows) / len(rows),
        "tokens": sum(float(row.get("total", 0.0)) for row in rows) / len(rows),
        "malformed": refused / calls if calls else 0.0,
    }


def append(path: Path, line: dict[str, Any]) -> None:
    """Add one run to the log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read(path: Path = ITERATIONS) -> list[dict[str, Any]]:
    """The runs of the log, oldest first."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
