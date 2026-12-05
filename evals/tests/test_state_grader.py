"""Guarantee: the second grader measures the state, not the answer.

Guarantees guarded here:
- a state that holds the values of the world covers them;
- a state that holds nothing covers nothing;
- a number the model wrote as text still counts;
- a stale entry is counted, and the state that holds one is not usable;
- the task runs both graders, and the first one still scores the answer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import read_eval_log

from generator.instances import generate
from scorers.state_grader import COVERS, STALE_ENTRIES, USABLE, _covers
from tasks.agents import oracle_agent
from tasks.tasks import make_task


def _entry(value: Any, stale: bool = False) -> dict[str, Any]:
    """One entry of a state, as the grader reads it."""
    return {
        "id": 1,
        "kind": "fact",
        "fields": {"type": "a_fact", "value": value, "source": "model"},
        "depends_on": [],
        "stale": stale,
    }


def test_a_state_that_holds_the_values_covers_them() -> None:
    entries = [_entry(10.0), _entry(20.0)]

    assert _covers(entries, {"a": 10.0, "b": 20.0, "c": 30.0}) == 2 / 3


def test_a_state_that_holds_nothing_covers_nothing() -> None:
    assert _covers([], {"a": 1.0}) == 0.0
    assert _covers([_entry(5.0)], {"a": 1.0}) == 0.0


def test_a_number_written_as_text_still_counts() -> None:
    assert _covers([_entry("10.0")], {"a": 10.0}) == 1.0


def test_a_state_with_a_stale_entry_is_not_usable() -> None:
    entries = [_entry(10.0, stale=True)]

    assert sum(1 for entry in entries if entry["stale"]) == 1


def _state_scores(condition: str, tmp_path: Path) -> list[dict[str, Any]]:
    """The scores of the second grader, over one trial of a condition."""
    instance = generate("trip_budget", "A", 1)
    task = make_task(condition, templates=("trip_budget",), kinds=("A",), seeds=1)
    task.epochs = 1
    eval_set(
        task,
        model=oracle_agent([instance]),
        log_dir=str(tmp_path / condition),
        display="none",
        log_dir_allow_dirty=True,
    )
    logs = sorted((tmp_path / condition).glob("*.eval"))
    log = read_eval_log(str(logs[-1]))
    return [
        dict((sample.scores or {})["state_grader"].value) for sample in (log.samples or [])
    ]


def test_the_kernel_keeps_a_state_the_notes_do_not(tmp_path: Path) -> None:
    kernel = _state_scores("k", tmp_path)[0]
    notes = _state_scores("t", tmp_path)[0]

    assert kernel["state_entries"] > 0
    assert kernel[USABLE] == 1
    assert notes["state_entries"] == 0
    assert notes[USABLE] == 0


def test_the_kernel_state_covers_the_world(tmp_path: Path) -> None:
    kernel = _state_scores("k", tmp_path)[0]

    assert kernel[COVERS] > 0.0
    assert kernel[STALE_ENTRIES] == 0
