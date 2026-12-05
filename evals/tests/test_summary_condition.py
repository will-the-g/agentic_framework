"""Guarantee: condition C is a summary the model itself writes.

Guarantees guarded here:
- the messages that leave the window are summarised by a model call;
- the summary is one message that replaces the state message of the condition;
- the summary calls are counted and attributed to the condition that made them;
- the old value is out of view, and only the summary carries it;
- under truncation, N with the stale agent fails with stale use on the kinds
  whose change arrives early.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import read_eval_log

from analysis.exporter import rows_from_log
from conditions.loop import STATE_LABEL
from conditions.state import CONDITION_STATES, RollingSummaryState
from generator.grammar import KIND_CHAIN, KIND_TOOL, KIND_USER
from generator.instances import generate
from tasks.agents import oracle_agent, stale_agent
from tasks.tasks import make_task

WINDOW = 12
SMALL_WINDOW = 2
SUMMARISED = "SUMMARY:"


def _scripted() -> RollingSummaryState:
    """A condition whose summariser is scripted: it keeps the text it was given."""
    condition = RollingSummaryState()

    async def summarizer(dropped: list[Any], previous: str) -> str:
        texts = [str(getattr(message, "content", "")) for message in dropped]
        return f"{SUMMARISED} {previous} | " + " | ".join(texts)

    condition.summarizer = summarizer
    return condition


def _run(
    condition: str,
    agent: Any,
    tmp_path: Path,
    kinds: tuple[str, ...] = (KIND_TOOL,),
    window: int = WINDOW,
) -> Any:
    """One trial of a condition with the scripted summariser and a window."""
    instances = [generate("trip_budget", kind, 1) for kind in kinds]
    task = make_task(condition, templates=("trip_budget",), kinds=kinds, seeds=1)
    task.epochs = 1
    CONDITION_STATES["c"] = _scripted
    os.environ["STATEKERNEL_WINDOW"] = str(window)
    try:
        eval_set(
            task,
            model=agent(instances),
            log_dir=str(tmp_path / f"{condition}-{window}"),
            display="none",
            log_dir_allow_dirty=True,
        )
    finally:
        os.environ.pop("STATEKERNEL_WINDOW", None)
        CONDITION_STATES["c"] = RollingSummaryState
    logs = sorted((tmp_path / f"{condition}-{window}").glob("*.eval"))
    return read_eval_log(str(logs[-1]))


def _state_messages(sample: Any) -> list[str]:
    """The state messages a trial showed."""
    return [
        str(message.content)
        for message in sample.messages
        if isinstance(getattr(message, "content", ""), str)
        and str(message.content).startswith(STATE_LABEL)
    ]


def test_the_summary_is_written_by_a_model_call(tmp_path: Path) -> None:
    log = _run("c", oracle_agent, tmp_path, window=SMALL_WINDOW)

    sample = (log.samples or [])[0]
    states = _state_messages(sample)
    assert states
    assert all(SUMMARISED in text for text in states)


def test_the_summary_is_one_message_that_is_replaced(tmp_path: Path) -> None:
    log = _run("c", oracle_agent, tmp_path, window=SMALL_WINDOW)

    sample = (log.samples or [])[0]
    states = _state_messages(sample)
    assert len(states) == 1


def test_the_summary_calls_are_counted_and_attributed(tmp_path: Path) -> None:
    log = _run("c", oracle_agent, tmp_path, window=SMALL_WINDOW)

    row = rows_from_log(log)[0]
    assert row["condition"] == "c"
    assert row["summary_calls"] > 0
    assert row["calls"] > int(row["turns"])


def test_a_condition_without_a_summary_makes_no_summary_call(tmp_path: Path) -> None:
    log = _run("n", oracle_agent, tmp_path, window=SMALL_WINDOW)

    row = rows_from_log(log)[0]
    assert row["summary_calls"] == 0


def test_the_old_value_is_out_of_view_and_only_the_summary_carries_it(tmp_path: Path) -> None:
    log = _run("c", stale_agent, tmp_path, window=SMALL_WINDOW)

    sample = (log.samples or [])[0]
    instance = generate("trip_budget", KIND_TOOL, 1)
    change = instance.spec.changes[0]
    old = str(next(fact.value for fact in instance.spec.facts if fact.name == change.fact))
    texts = [str(getattr(message, "content", "")) for message in sample.messages]
    states = _state_messages(sample)
    others = [text for text in texts if text not in states]

    assert any(old in text for text in states)
    assert not any(old in text for text in others)


def test_n_under_truncation_fails_with_stale_use(tmp_path: Path) -> None:
    log = _run("n", stale_agent, tmp_path, kinds=(KIND_TOOL, KIND_USER, KIND_CHAIN))

    for sample in log.samples or []:
        values = dict((sample.scores or {})["grader"].value)
        assert values["success"] == 0, sample.id
        assert values["stale_use"] == 1, sample.id
