"""The loop every condition shares.

A turn is exactly one model call: the loop asks the model once, runs the tool
calls itself, and asks again. The changes arrive on their turn, and the state
message is replaced before every model call rather than accumulating.

Only the state mechanism differs between the conditions: the domain tools, the
limits and the events are the same.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model
from inspect_ai.model._call_tools import execute_tools
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolDef

from conditions.long_track import (
    NUDGE,
    PROTOCOL_FAILURE,
    PROTOCOL_OUTCOME,
    LongTrack,
    for_spec,
)
from conditions.state import Flags, rule_of
from config.study import load_study
from generator.grammar import Change, Spec
from stop import STOPPER, GracefulStop
from worlds.schedule import Schedule
from worlds.world import World, tool_parameters, world_from

STATE_LABEL = "CURRENT STATE"
REFUSED = "Refused:"
MAX_TURNS = 25
SUMMARY_PROMPT_DIR = Path(__file__).resolve().parents[1] / "config" / "prompts"
PREMATURE_NOTICE = "New information has arrived, so the task is not final yet. Answer again."
ANSWER_RECEIVED = "The answer was received."
ANSWER_PARAMETER = {
    "type": "object",
    "description": "The answer: an object with the fields value and count.",
}


@dataclass
class Trial:
    """What one trial keeps: the world, the schedule and the condition's state."""

    spec: Spec
    world: World
    schedule: Schedule
    condition: Any
    turn: int = 0
    calls: int = 0
    on_time: bool | None = None
    remaining: tuple[Change, ...] = ()
    submission: dict[str, float] | None = None
    premature: int = 0
    flags: Flags = field(default_factory=Flags)
    world_refusals: int = 0
    world_rules: dict[str, int] = field(default_factory=dict)
    summary_calls: int = 0
    summary_usage: dict[str, int] = field(
        default_factory=lambda: {"input": 0, "cached_input": 0, "output": 0, "reasoning": 0}
    )
    long: LongTrack | None = None


async def run_session(state: TaskState, generate: Any) -> TaskState:
    """The loop: one model call per turn, the tools, the changes, the state message."""
    trial = trial_from(state)
    if STOPPER.requested:
        await _wait_out_the_grace_period()
        raise GracefulStop("the run was asked to stop")
    state.tools.extend([tool.as_tool() for tool in world_tools(trial)])
    state.tools.extend([tool.as_tool() for tool in trial.condition.tools(trial.flags)])
    state.tools.append(submit_tool(trial).as_tool())
    for turn in range(1, MAX_TURNS + 1):
        trial.turn = turn
        _deliver_due(trial, state)
        _show_state(state, trial)
        _watch_long_track(trial, state)
        dropped = _cut(state)
        if trial.long is not None and dropped:
            trial.long.note_dropped(dropped)
        if dropped and trial.condition.summarises:
            await _summarise(state, trial, dropped)
            _show_state(state, trial)
        _note_out_of_view(trial, state)
        state = await generate(state, tool_calls="none")
        trial.calls += 1
        _note_long_track(trial, state, turn)
        await _run_tools(state, trial)
        if trial.submission is not None:
            break
    state.store.set("world", trial.world.snapshot())
    state.store.set("entries", trial.condition.snapshot())
    state.store.set("premature", trial.premature)
    state.store.set("turns", trial.turn)
    state.store.set("calls", trial.calls)
    state.store.set("on_time", trial.on_time)
    state.store.set("flags", trial.flags.calls)
    state.store.set("submission", trial.submission)
    state.store.set("summary_calls", trial.summary_calls)
    state.store.set("summary_usage", trial.summary_usage)
    state.store.set("world_refusals", trial.world_refusals)
    state.store.set("world_rules", trial.world_rules)
    _store_long_track(trial, state)
    return state


def _watch_long_track(trial: Trial, state: TaskState) -> None:
    """The long track watches the messages that carry the value that will change."""
    if trial.long is None:
        return
    trial.long.watch(list(state.messages))


def _note_out_of_view(trial: Trial, state: TaskState) -> None:
    """The long track notes the turn the old value left the view of the model."""
    track = trial.long
    if track is None or track.out_of_view_turn:
        return
    if track.out_of_view(list(state.messages)):
        track.out_of_view_turn = trial.turn


def _note_long_track(trial: Trial, state: TaskState, turn: int) -> None:
    """The long track notes the size of the history and the first use of the value."""
    if trial.long is None:
        return
    messages = list(state.messages)
    trial.long.note_history(messages)
    if trial.long.first_use_turn:
        return
    if trial.long.in_view(messages):
        trial.long.note_use(turn, trial.long.history_tokens)


def _store_long_track(trial: Trial, state: TaskState) -> None:
    """The long track writes down what it saw, so the report can say it."""
    if trial.long is None:
        return
    track = trial.long
    state.store.set("long_first_use", track.first_use_turn)
    state.store.set("long_event_turn", track.event_turn)
    state.store.set("long_out_of_view", track.out_of_view_turn)
    state.store.set("long_nudged", track.nudged)
    state.store.set("long_growth", track.growth)
    state.store.set("long_window_tokens", track.event_window)
    state.store.set("long_event_growth", track.event_growth)
    state.store.set("long_protocol_failure", track.protocol_failure)
    state.store.set("long_track", 1)
    state.store.set("long_outcome", PROTOCOL_OUTCOME if track.protocol_failure else "")


async def _run_tools(state: TaskState, trial: Trial) -> None:
    """The tool calls of the last model call are executed here, not by Inspect."""
    if not state.messages or state.messages[-1].role != "assistant":
        return
    calls = list(getattr(state.messages[-1], "tool_calls", None) or [])
    if not calls:
        return
    result = await execute_tools(state.messages, state.tools)
    state.messages.extend(result.messages)
    _record_calls(trial, calls, result.messages)


def _record_calls(trial: Trial, calls: list[Any], results: list[Any]) -> None:
    """The harness records the domain calls, so the model can cite them."""
    errors = {
        str(getattr(message, "tool_call_id", "")): getattr(message, "error", None)
        for message in results
    }
    for message in results:
        content = str(getattr(message, "content", ""))
        if not content.startswith(REFUSED):
            continue
        rule = rule_of(content)
        trial.world_refusals += 1
        trial.world_rules[rule] = trial.world_rules.get(rule, 0) + 1
    for call in calls:
        if call.function == "submit":
            continue
        trial.condition.record_tool_call(
            call.function, dict(call.arguments), errors.get(str(call.id)) is None
        )


async def _wait_out_the_grace_period() -> None:
    """Let the samples that are in flight finish, then stop."""
    import asyncio

    while STOPPER.remaining() > 0:
        await asyncio.sleep(min(0.2, STOPPER.remaining()))


def trial_from(state: TaskState) -> Trial:
    """The trial of a sample: a fresh world, a fresh schedule and a fresh state."""
    spec = spec_from_state(state)
    condition = _condition(spec, state)
    schedule = Schedule(spec.changes)
    trial = Trial(
        spec=spec,
        world=world_from(spec),
        schedule=schedule,
        condition=condition,
        remaining=spec.changes,
    )
    trial.long = for_spec(spec, truncation_window())
    state.store.set("condition", condition.name)
    return trial


def spec_from_state(state: TaskState) -> Spec:
    """The spec of the sample, read back from its metadata."""
    from generator.instances import spec_from_dict

    metadata = state.metadata or {}
    raw = metadata.get("spec")
    if not isinstance(raw, dict):
        raise ValueError("the sample carries no spec")
    return spec_from_dict(raw)


def _condition(spec: Spec, state: TaskState) -> Any:
    """The state of the condition this trial runs under."""
    from conditions.state import CONDITION_STATES

    metadata = state.metadata or {}
    name = str(metadata.get("condition", "n"))
    return CONDITION_STATES[name]()


def world_tools(trial: Trial) -> list[ToolDef]:
    """The domain tools of the world."""
    from worlds.world import world_tools as tools_of

    return tools_of(trial.world)


def _deliver_due(trial: Trial, state: TaskState) -> None:
    """The changes of this turn reach the world and the model."""
    if trial.long is not None:
        _deliver_by_schedule(trial, state)
        return
    due = tuple(change for change in trial.remaining if change.turn == trial.turn)
    if not due:
        return
    trial.remaining = tuple(change for change in trial.remaining if change.turn != trial.turn)
    trial.schedule.apply(trial.world, due)
    trial.on_time = True
    for change in due:
        state.messages.append(ChatMessageUser(content=trial.schedule.notice(change)))


def _deliver_by_schedule(trial: Trial, state: TaskState) -> None:
    """The change of the long track arrives when the history says it may.

    The change waits until the old value has left the view of the model and the
    history has grown by more than a window length since the model first used
    the value.
    """
    track = trial.long
    if track is None or track.event_turn or not trial.remaining:
        return
    if not track.due(list(state.messages), truncation_window()):
        return
    due = trial.remaining
    trial.remaining = ()
    trial.schedule.apply(trial.world, due)
    trial.on_time = True
    for change in due:
        state.messages.append(ChatMessageUser(content=trial.schedule.notice(change)))
    track.event_turn = trial.turn
    track.event_tokens = track.history_tokens
    track.event_growth = track.growth
    track.event_window = track.window_size(list(state.messages), truncation_window())


def _show_state(state: TaskState, trial: Trial) -> None:
    """The state message is replaced, not accumulated."""
    text = trial.condition.text()
    if text is None:
        return
    state.messages = [message for message in state.messages if not _is_state_message(message)]
    state.messages.append(ChatMessageUser(content=f"{STATE_LABEL}\n{text}"))


def _cut(state: TaskState) -> list[Any]:
    """The history is cut to the window the study gives, and what left is returned.

    A long session does not fit in the context of a model, so the harness keeps
    the last few messages and the system prompt. The state message is the last
    one, so the state of a condition survives the cut; the history does not.
    """
    window = truncation_window()
    if window <= 0 or len(state.messages) <= window + 1:
        return []
    dropped = state.messages[1:-window]
    state.messages = [state.messages[0], *state.messages[-window:]]
    return dropped


async def _summarise(state: TaskState, trial: Trial, dropped: list[Any]) -> None:
    """The messages that left the window are summarised by the model itself.

    The summary is one message that replaces the state message of the condition,
    and the calls and tokens of the summariser are the condition's own cost.
    """
    previous = str(trial.condition.text() or "")
    if trial.condition.summarizer is None:
        output = await get_model(str(state.model)).generate(summary_messages(dropped, previous))
        text = str(getattr(output, "completion", "") or "")
        usage = getattr(output, "usage", None)
        trial.summary_usage["input"] += int(getattr(usage, "input_tokens", 0) or 0)
        trial.summary_usage["cached_input"] += int(
            getattr(usage, "input_tokens_cache_read", 0) or 0
        )
        trial.summary_usage["output"] += int(getattr(usage, "output_tokens", 0) or 0)
        trial.summary_usage["reasoning"] += int(getattr(usage, "reasoning_tokens", 0) or 0)
    else:
        text = str(await trial.condition.summarizer(dropped, previous))
    trial.condition.set_summary(text)
    trial.summary_calls += 1


def summary_messages(dropped: list[Any], previous: str) -> list[Any]:
    """The messages of a summariser call: the instruction, the summary and what left."""
    lines = [
        f"{getattr(message, 'role', '')}: {getattr(message, 'content', '')}"
        for message in dropped
    ]
    return [
        ChatMessageSystem(content=summary_block()),
        ChatMessageUser(
            content=(
                "The summary so far:\n"
                f"{previous or '(nothing yet)'}\n\n"
                "The messages that are leaving the window:\n"
                + "\n".join(lines)
                + "\n\nWrite the new summary."
            )
        ),
    ]


def summary_block() -> str:
    """The fixed instruction of the summariser."""
    return (SUMMARY_PROMPT_DIR / "summary.md").read_text(encoding="utf-8")


def truncation_window() -> int:
    """How many messages of the history the harness keeps, or zero for all of them.

    The environment wins over the settings, so a run can set the window without
    changing the study.
    """
    chosen = os.environ.get("STATEKERNEL_WINDOW", "")
    if chosen:
        return int(chosen)
    study = load_study().get("study", {})
    limits = dict(study.get("limits", {}))
    return int(limits.get("truncation_window", 0))


def _is_state_message(message: Any) -> bool:
    """True when the message is the state message of the condition."""
    content = getattr(message, "content", "")
    return isinstance(content, str) and content.startswith(STATE_LABEL)


def submit_tool(trial: Trial) -> ToolDef:
    """The tool the answer is handed in with."""

    async def submit(answer: Any) -> str:
        """Hand in the answer, as an object."""
        if trial.long is not None and not trial.long.event_turn:
            return _long_track_holds(trial)
        if trial.remaining:
            return _premature(trial)
        try:
            value, stringified = _answer(answer)
        except (TypeError, ValueError):
            return (
                f"{REFUSED} rule=invalid_parameter_type field=answer. The answer must be "
                "an object with the fields value and count."
            )
        trial.flags.note("submit", stringified)
        trial.submission = value
        return ANSWER_RECEIVED

    return ToolDef(
        tool=submit,
        name="submit",
        description="Hand in the final answer, as an object.",
        parameters=tool_parameters(answer=dict(ANSWER_PARAMETER)),
    )


def _long_track_holds(trial: Trial) -> str:
    """The long track holds the answer back: the change has not arrived yet.

    The model is nudged once, so that it keeps working and the window of the
    harness overflows. A model that hands in a second answer before the change
    arrived broke the protocol of the track.
    """
    track = trial.long
    if track is None:
        return NUDGE
    if track.nudged:
        track.protocol_failure = True
        return PROTOCOL_FAILURE
    track.nudged += 1
    return NUDGE


def _premature(trial: Trial) -> str:
    """The model submitted too early: the change arrives and the answer is not taken."""
    notices = [trial.schedule.notice(change) for change in trial.remaining]
    trial.schedule.apply(trial.world, trial.remaining)
    trial.remaining = ()
    trial.on_time = False
    trial.premature += 1
    return f"{PREMATURE_NOTICE} {' '.join(notices)}"


def _answer(answer: Any) -> tuple[dict[str, float], bool]:
    """The answer the model handed in, and whether it arrived as a string."""
    if isinstance(answer, str):
        parsed = json.loads(answer)
        return _numbers(parsed), True
    return _numbers(answer), False


def _numbers(raw: Any) -> dict[str, float]:
    """The numbers of an answer."""
    if not isinstance(raw, dict):
        raise ValueError("the answer is not an object")
    return {str(key): float(value) for key, value in raw.items()}
