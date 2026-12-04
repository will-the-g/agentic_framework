"""Guarantee: under K the harness records the domain calls in the state.

Guarantees guarded here:
- the recorded results show up in the next state message, with the ids a model can
  cite in tool_event;
- the submit call is not recorded;
- the conditions N and T record nothing;
- two trials of one sample do not share a kernel.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import read_eval_log

from generator.instances import generate
from tasks.agents import oracle_agent
from tasks.tasks import make_task

RECORDED = "RECORDED TOOL RESULTS"


def _run(condition: str, tmp_path: Path, epochs: int = 1) -> Any:
    """Run the scripted agents under a condition and return the log."""
    instances = [generate("trip_budget", "A", 1)]
    tmp_path.mkdir(parents=True, exist_ok=True)
    task = make_task(condition, templates=("trip_budget",), kinds=("A",), seeds=1)
    task.epochs = epochs
    eval_set(
        task,
        model=oracle_agent(instances),
        log_dir=str(tmp_path),
        display="none",
    )
    logs = sorted(tmp_path.glob("*.eval"))
    return read_eval_log(str(logs[-1]))


def _state_messages(sample: Any) -> list[str]:
    """The state messages of a trial."""
    return [
        str(message.content)
        for message in sample.messages
        if isinstance(getattr(message, "content", ""), str)
        and str(message.content).startswith("CURRENT STATE")
    ]


def test_the_recorded_results_show_up_in_the_next_state_message(tmp_path: Path) -> None:
    log = _run("k", tmp_path)

    sample = log.samples[0]
    messages = _state_messages(sample)
    recorded = [message for message in messages if RECORDED in message]

    assert recorded
    assert "ev_" in recorded[0]
    assert "list_legs" in recorded[0]
    assert "completed" in recorded[0]


def test_the_submit_call_is_not_recorded(tmp_path: Path) -> None:
    log = _run("k", tmp_path)

    sample = log.samples[0]
    recorded = [message for message in _state_messages(sample) if RECORDED in message]

    assert recorded
    assert "submit" not in recorded[0]


def test_the_other_conditions_record_nothing(tmp_path: Path) -> None:
    for condition in ("n", "t"):
        log = _run(condition, tmp_path / condition)

        sample = log.samples[0]
        assert not [message for message in _state_messages(sample) if RECORDED in message]


def test_two_trials_do_not_share_a_kernel(tmp_path: Path) -> None:
    log = _run("k", tmp_path, epochs=2)

    samples = log.samples or []
    assert len(samples) == 2
    ids = []
    for sample in samples:
        recorded = [message for message in _state_messages(sample) if RECORDED in message]
        assert recorded
        ids.append(json.dumps(recorded[-1]))
    assert ids[0] == ids[1]
