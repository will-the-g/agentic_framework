"""Guarantee: the exporter reads the logs Inspect writes.

Guarantees guarded here:
- the rows of a log hold what the scorer returned;
- re-scoring from the stored log gives the same rows, with no model calls;
- the row carries the tokens, the calls and the turns of the trial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import read_eval_log

from analysis.exporter import rows_from_log
from generator.instances import generate
from scorers.grader import OVER_INVALIDATION, STALE_USE, SUCCESS, grade
from tasks.agents import oracle_agent
from tasks.tasks import make_task


def _run(tmp_path: Path) -> Any:
    """Run the scripted agents and read the log back."""
    instances = [generate("trip_budget", kind, 1) for kind in ("A", "B", "C", "D", "E")]
    task = make_task("k", templates=("trip_budget",), kinds=("A", "B", "C", "D", "E"), seeds=1)
    task.epochs = 2
    eval_set(task, model=oracle_agent(instances), log_dir=str(tmp_path), display="none")
    logs = sorted(tmp_path.glob("*.eval"))
    return read_eval_log(str(logs[-1]))


def _rescore(log: Any) -> list[dict[str, Any]]:
    """The rows of a log, scored again from the stored data alone."""
    rows = []
    for sample in log.samples or []:
        metadata = sample.metadata or {}
        submission = _submission(sample)
        values = grade(
            submission=submission,
            oracle=dict(metadata["oracle"]),
            stale=dict(metadata["stale"]),
            world=dict((sample.store or {}).get("world", {})),
            expected_world=dict(metadata["world"]),
            kind=str(metadata["kind"]),
            tolerance=float(metadata["tolerance"]),
        )
        rows.append(
            {
                "success": values[SUCCESS],
                "stale_use": values[STALE_USE],
                "over_invalidation": values[OVER_INVALIDATION],
            }
        )
    return rows


def _submission(sample: Any) -> dict[str, float] | None:
    """The answer of a trial, read from its submit call."""
    import json

    for message in reversed(sample.messages):
        for call in getattr(message, "tool_calls", None) or []:
            if call.function != "submit":
                continue
            raw = call.arguments.get("answer")
            if isinstance(raw, str):
                raw = json.loads(raw)
            if isinstance(raw, dict):
                return {str(key): float(value) for key, value in raw.items()}
    return None


def test_the_rows_hold_what_the_scorer_returned(tmp_path: Path) -> None:
    log = _run(tmp_path)

    rows = rows_from_log(log)

    assert rows
    for row, sample in zip(rows, log.samples, strict=True):
        score = next(iter((sample.scores or {}).values())).value
        assert row["success"] == score[SUCCESS]
        assert row["stale_use"] == score[STALE_USE]
        assert row["over_invalidation"] == score[OVER_INVALIDATION]


def test_rescoring_from_the_stored_log_gives_the_same_rows(tmp_path: Path) -> None:
    log = _run(tmp_path)

    rows = rows_from_log(log)
    rescored = _rescore(log)

    assert [(row["success"], row["stale_use"], row["over_invalidation"]) for row in rows] == [
        (row["success"], row["stale_use"], row["over_invalidation"]) for row in rescored
    ]


def test_the_row_carries_the_tokens_the_calls_and_the_turns(tmp_path: Path) -> None:
    log = _run(tmp_path)

    rows = rows_from_log(log)

    assert rows
    for row in rows:
        assert row["input_tokens"] > 0
        assert row["output_tokens"] > 0
        assert row["calls"] == row["turns"]
        assert row["calls"] >= 1
        assert 0.0 <= row["stringified_args"] <= 1.0
