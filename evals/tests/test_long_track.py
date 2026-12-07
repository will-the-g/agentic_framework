"""Guarantee: the long track has a window, a summary and a late change.

Guarantees guarded here:
- the harness cuts the history to the window and keeps the system prompt and
  the state message;
- the state message is the last message, so the state of a condition survives
  the cut;
- condition C holds the same state as K and shows it shorter;
- the kind F change arrives late;
- the study names the long track;
- the change of the long track arrives when the history says it may: after the
  old value has left the view and after the history has grown by more than a
  window length;
- a trial that hands in an answer before the change arrived is nudged once, and
  a second answer is a protocol failure;
- the replay of a stored long track rebuilds the window at every turn.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import ChatMessageSystem, ChatMessageUser

from conditions.long_track import (
    NUDGE,
    PROTOCOL_FAILURE,
    PROTOCOL_OUTCOME,
    LongTrack,
    for_spec,
    value_in_text,
)
from conditions.loop import STATE_LABEL, Trial, _cut, submit_tool, truncation_window
from conditions.state import CompactState, KernelState, NoState
from config.study import load_study
from generator.grammar import KIND_LATE
from generator.instances import generate
from worlds.schedule import Schedule
from worlds.world import world_from

EARLY_TURN = 5
LATE_TURN = 12
LOGS = Path(__file__).resolve().parents[1] / "runs" / "logs"
LONG_RUN = LOGS / "long" if (LOGS / "long").exists() else LOGS / "pilot" / "long"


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
        _cut(state)
    finally:
        os.environ.pop("STATEKERNEL_WINDOW", None)

    assert len(state.messages) == 5
    assert state.messages[0].role == "system"


def test_the_state_message_survives_the_cut() -> None:
    _window(4)
    try:
        state = _state(20)
        _cut(state)
    finally:
        os.environ.pop("STATEKERNEL_WINDOW", None)

    assert str(state.messages[-1].content).startswith(STATE_LABEL)


def test_no_window_keeps_the_whole_history() -> None:
    os.environ.pop("STATEKERNEL_WINDOW", None)
    state = _state(20)
    _cut(state)

    assert len(state.messages) == 22


def test_the_window_comes_from_the_settings_when_the_environment_is_silent() -> None:
    os.environ.pop("STATEKERNEL_WINDOW", None)
    limits = dict(load_study().get("study", {}).get("limits", {}))

    assert truncation_window() == int(limits.get("truncation_window", 0))


def test_the_summary_holds_the_same_state_as_the_kernel() -> None:
    kernel = KernelState()
    summary = CompactState()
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


def test_a_trial_of_another_kind_is_not_a_long_track_trial() -> None:
    instance = generate("trip_budget", "A", 1)

    assert for_spec(instance.spec, 12) is None
    assert for_spec(generate("trip_budget", KIND_LATE, 1).spec, 0) is None


def _big(count: int) -> list[Any]:
    """Messages of a thousand tokens each."""
    return [ChatMessageUser(content="x" * 4000) for _ in range(count)]


def test_the_change_waits_for_the_history_to_grow() -> None:
    track = _track()
    value = ChatMessageUser(content='[{"name": "price_1", "value": 108.0}]')
    messages = [value] + _big(12)

    track.watch([value])
    track.note_history(messages)
    track.note_use(2, track.history_tokens)

    assert not track.due(messages, 12)


def test_the_change_arrives_after_the_old_value_left_the_view() -> None:
    track = _track()
    value = ChatMessageUser(content='[{"name": "price_1", "value": 108.0}]')
    start = [value] + _big(12)

    track.watch([value])
    track.note_history(start)
    track.note_use(2, track.history_tokens)

    later = _big(12)
    track.note_history(later)

    assert not track.due(later, 12)


def test_the_change_waits_for_a_window_and_a_half_of_history() -> None:
    track = _track()
    value = ChatMessageUser(content='[{"name": "price_1", "value": 108.0}]')
    start = [value] + _big(12)

    track.watch([value])
    track.note_history(start)
    track.note_use(2, track.history_tokens)

    grown = _big(12) + _big(20)
    track.note_history(grown)

    assert track.due(grown, 12)


def test_the_value_is_found_as_a_number_of_its_own() -> None:
    assert value_in_text('{"value": 108.0}', 108.0)
    assert value_in_text("the price is 108.0", 108.0)
    assert not value_in_text("the price is 1080.0", 108.0)
    assert not value_in_text("the price is 2108.0", 108.0)


def test_an_answer_before_the_change_is_nudged_once() -> None:
    trial = _trial()

    first = asyncio.run(submit_tool(trial).tool(answer={"value": 1.0, "count": 1.0}))
    second = asyncio.run(submit_tool(trial).tool(answer={"value": 1.0, "count": 1.0}))

    assert first == NUDGE
    assert second == PROTOCOL_FAILURE
    assert trial.long is not None
    assert trial.long.protocol_failure
    assert trial.submission is None


def test_a_trial_of_the_long_track_writes_down_what_it_saw() -> None:
    instance = generate("trip_budget", KIND_LATE, 1)
    track = for_spec(instance.spec, 12)

    assert track is not None
    assert track.fact == instance.spec.changes[0].fact
    assert track.old_value != track.new_value


def test_the_change_arrives_against_a_model_that_keeps_working(tmp_path: Path) -> None:
    """The change arrives when the history has grown, and the window overflowed."""
    from inspect_ai import eval_set

    from analysis.exporter import logs_in, rows_from_log
    from tasks.tasks import instance_sample, mixed_task

    instance = generate("trip_budget", KIND_LATE, 1)
    samples = [instance_sample(instance, "n"), instance_sample(instance, "c")]
    os.environ["STATEKERNEL_WINDOW"] = "12"
    try:
        task = mixed_task(samples, 1)
        eval_set(
            task,
            model=_working([instance]),
            log_dir=str(tmp_path / "long"),
            display="none",
            log_dir_allow_dirty=True,
        )
    finally:
        os.environ.pop("STATEKERNEL_WINDOW", None)

    rows = [row for log in logs_in(tmp_path / "long") for row in rows_from_log(log)]
    assert rows
    for row in rows:
        assert row["long_first_use"] > 0
        assert row["long_event_turn"] > row["long_first_use"]
        assert 0 < row["long_out_of_view"] <= row["long_event_turn"]
        assert row["long_event_growth"] >= 1.5 * row["long_window_tokens"]
    summaries = [row for row in rows if row["condition"] == "c"]
    assert summaries and all(row["summary_calls"] > 0 for row in summaries)


def _working(instances: list[Any]) -> Any:
    """A model that reads the world, works for a while, and answers at the change."""
    from inspect_ai.model import ModelOutput, get_model

    from tasks.agents import MOCK_MODEL, _call, _changed, _submit, _turn

    async def respond(messages: list[Any], tools: list[Any]) -> ModelOutput:
        names = [tool.name for tool in tools]
        read = next((name for name in names if name.startswith("list_")), None)
        if read is not None and not any(
            call.function == read
            for message in messages
            for call in getattr(message, "tool_calls", None) or []
        ):
            return _call(read, {})
        instance = instances[0]
        if instance.spec.changes and _changed(messages) >= len(instance.spec.changes):
            return _submit(dict(instance.oracle))
        if _turn(messages) > 30:
            return _submit(dict(instance.oracle))
        return ModelOutput.from_content(model=MOCK_MODEL, content="working " * 200)

    def outputs(
        messages: list[Any],
        tools: list[Any],
        tool_choice: Any,
        config: Any,
    ) -> Any:
        return respond(messages, tools)

    return get_model(MOCK_MODEL, memoize=False, custom_outputs=outputs)


def test_the_replay_of_a_stored_long_track_rebuilds_the_window() -> None:
    """The replay of the run of round 0 says what the model could see."""
    if not LONG_RUN.exists():
        pytest.skip("the long track of round 0 is not in this checkout")
    from analysis.long_track import replays

    for item in replays(LONG_RUN):
        assert item.first_use > 0
        for turn in item.turns:
            assert turn.window_messages <= item.window
            assert turn.window_tokens <= turn.tokens
        if item.event_turn:
            assert item.event_turn > item.first_use


def test_the_protocol_failure_has_its_own_outcome() -> None:
    assert PROTOCOL_OUTCOME == "long_track_protocol_failure"


def _track() -> LongTrack:
    """The long track of a trial of the kind F."""
    instance = generate("trip_budget", KIND_LATE, 1)
    track = for_spec(instance.spec, 12)
    assert track is not None
    return track


def _trial() -> Trial:
    """A trial of the long track, with the change still to come."""
    instance = generate("trip_budget", KIND_LATE, 1)
    track = for_spec(instance.spec, 12)
    assert track is not None
    return Trial(
        spec=instance.spec,
        world=world_from(instance.spec),
        schedule=Schedule(instance.spec.changes),
        condition=NoState(),
        remaining=instance.spec.changes,
        long=track,
    )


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
