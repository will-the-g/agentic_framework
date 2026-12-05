"""The independent check of a whole run: every trial, read back from its log.

The first grader scores a trial inside the run. This reads the same trials again,
recomputes the verdict with the independent check, and names every trial where the
two do not agree.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from analysis.exporter import logs_in
from scorers.independent import check
from tasks.tasks import instance_of

FIELDS = ("success", "stale_use", "over_invalidation", "partial")


def disagreements_in(log_path: Path) -> list[str]:
    """Every trial of a run where the independent check and the grader differ."""
    found: list[str] = []
    for log in logs_in(log_path):
        for sample in log.samples or []:
            found.extend(_disagreements(sample))
    return found


def checked_trials(log_path: Path) -> int:
    """How many trials of a run the independent check read."""
    return sum(len(log.samples or []) for log in logs_in(log_path))


def _disagreements(sample: Any) -> list[str]:
    """The fields of one trial where the two checks differ."""
    store = sample.store or {}
    scores = sample.scores or {}
    graded = scores.get("grader")
    if graded is None:
        return []
    values = dict(getattr(graded, "value", {}) or {})
    try:
        instance = instance_of(sample)
    except Exception as error:  # a trial the harness could not rebuild is named, not hidden
        return [f"{sample.id}: the instance could not be rebuilt ({error})"]
    submission = store.get("submission")
    checked = check(
        dict(submission) if isinstance(submission, dict) else None,
        instance,
        dict(store.get("world", {})),
    )
    return [
        f"{sample.id}: {field} graded {values.get(field)} checked {checked.get(field)}"
        for field in FIELDS
        if values.get(field) != checked.get(field)
    ]
