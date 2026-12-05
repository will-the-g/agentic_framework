"""Guarantee: the long track has a window, a summary and a late change.

Guarantees guarded here:
- the harness cuts the history to the window and keeps the system prompt and
  the state message;
- the state message is the last message, so the state of a condition survives
  the cut;
- condition C holds the same state as K and shows it shorter;
- the kind F change arrives late;
- the study names the long track.
"""

from __future__ import annotations

import os
from typing import Any

from inspect_ai.model import ChatMessageSystem, ChatMessageUser

from conditions.loop import STATE_LABEL, _truncate, truncation_window
from conditions.state import KernelState, SummaryState
from config.study import load_study
from generator.grammar import KIND_LATE
from generator.instances import generate

EARLY_TURN = 5
LATE_TURN = 12


def _state(messages: int) -> Any:
    """A task state with a history of the given length."""
    from inspect_ai.solver import TaskState

    state = TaskState(
        model="mock",
        sample_id="s",
        epoch=1,
        input="the question",
        messages=[],
    )
    state.messages = [ChatMessageSystem(content="the system prompt")]
    for index in range(messages):
        state.messages.append(ChatMessageUser(content=f"message {index}"))
    state.messages.append(ChatMessageUser(content=f"{STATE_LABEL}\nSYSTEM STATE"))
    return state


def _window(messages: int) -> None:
    """Set the window of the harness for the test."""
    os.environ["STATEKERNEL_WINDOW"] = str(messages)


def test_the_history_is_cut_to_the_window() -> None:
    _window(4)
    try:
        state = _state(20)
        _truncate(state)
    finally:
        os.environ.pop("STATEKERNEL_WINDOW", None)

    assert len(state.messages) == 5
    assert state.messages[0].role == "system"


def test_the_state_message_survives_the_cut() -> None:
    _window(4)
    try:
        state = _state(20)
        _truncate(state)
    finally:
        os.environ.pop("STATEKERNEL_WINDOW", None)

    assert str(state.messages[-1].content).startswith(STATE_LABEL)


def test_no_window_keeps_the_whole_history() -> None:
    os.environ.pop("STATEKERNEL_WINDOW", None)
    state = _state(20)
    _truncate(state)

    assert len(state.messages) == 22


def test_the_window_comes_from_the_settings_when_the_environment_is_silent() -> None:
    os.environ.pop("STATEKERNEL_WINDOW", None)
    limits = dict(load_study().get("study", {}).get("limits", {}))

    assert truncation_window() == int(limits.get("truncation_window", 0))


def test_the_summary_holds_the_same_state_as_the_kernel() -> None:
    kernel = KernelState()
    summary = SummaryState()
    instance = generate("trip_budget", "A", 1)
    for state in (kernel, summary):
        state.runtime.apply_proposal(
            _proposal_of(instance)
        )

    assert kernel.runtime.node.entries.keys() == summary.runtime.node.entries.keys()
    assert summary.text() is not None
    assert len(str(summary.text())) < len(str(kernel.text()))


def test_the_change_of_the_kind_f_arrives_late() -> None:
    late = generate("trip_budget", KIND_LATE, 1)
    early = generate("trip_budget", "A", 1)

    assert late.spec.changes
    assert all(change.turn >= LATE_TURN for change in late.spec.changes)
    assert all(change.turn < EARLY_TURN for change in early.spec.changes)


def test_the_study_names_the_long_track() -> None:
    track = dict(load_study().get("study", {}).get("long_track", {}))

    assert track.get("truncation_window", 0) > 0
    assert "F" in list(track.get("kinds", []))
    assert "c" in list(track.get("conditions", []))


def _proposal_of(instance: Any) -> Any:
    """A proposal that writes what the instance read into the state."""
    from statekernel import Operation, Proposal

    return Proposal(
        proposal_id="p1",
        operations=[
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {
                        "type": "price_1",
                        "value": instance.spec.facts[0].value,
                        "source": "model",
                    },
                },
            )
        ],
    )
