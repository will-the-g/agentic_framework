"""The loop every condition shares.

The model is called, its tools are run, the changes arrive on their turn, and the
state message is replaced before every call. Only the state mechanism differs
between the conditions: the domain tools, the limits and the events are the same.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from inspect_ai.model import ChatMessageUser
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolDef

from generator.grammar import Change, Spec
from worlds.schedule import Schedule
from worlds.world import World, tool_parameters, world_from

STATE_LABEL = "CURRENT STATE"
MAX_TURNS = 25
PREMATURE_NOTICE = "New information has arrived, so the task is not final yet. Answer again."
ANSWER_RECEIVED = "The answer was received."


@dataclass
class Trial:
    """What one trial keeps: the world, the schedule and the condition's state."""

    spec: Spec
    world: World
    schedule: Schedule
    condition: Any
    turn: int = 0
    remaining: tuple[Change, ...] = ()
    submission: dict[str, float] | None = None
    premature: int = 0


async def run_session(state: TaskState, generate: Any) -> TaskState:
    """The loop: the model, its tools, the changes, and the state message."""
    trial = trial_from(state)
    state.tools.extend([tool.as_tool() for tool in world_tools(trial)])
    state.tools.extend(trial.condition.tools())
    state.tools.append(submit_tool(trial).as_tool())
    for turn in range(1, MAX_TURNS + 1):
        trial.turn = turn
        _deliver_due(trial, state)
        _show_state(state, trial)
        state = await generate(state)
        if trial.submission is not None:
            break
    state.store.set("world", trial.world.snapshot())
    state.store.set("premature", trial.premature)
    state.store.set("turns", trial.turn)
    state.store.set("submission", trial.submission)
    return state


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
    due = tuple(change for change in trial.remaining if change.turn == trial.turn)
    if not due:
        return
    trial.remaining = tuple(change for change in trial.remaining if change.turn != trial.turn)
    trial.schedule.apply(trial.world, due)
    for change in due:
        state.messages.append(ChatMessageUser(content=trial.schedule.notice(change)))


def _show_state(state: TaskState, trial: Trial) -> None:
    """The state message is replaced, not accumulated."""
    text = trial.condition.text()
    if text is None:
        return
    state.messages = [message for message in state.messages if not _is_state_message(message)]
    state.messages.append(ChatMessageUser(content=f"{STATE_LABEL}\n{text}"))


def _is_state_message(message: Any) -> bool:
    """True when the message is the state message of the condition."""
    content = getattr(message, "content", "")
    return isinstance(content, str) and content.startswith(STATE_LABEL)


def submit_tool(trial: Trial) -> ToolDef:
    """The tool the answer is handed in with."""

    async def submit(answer: str) -> str:
        """Hand in the answer, as a JSON object."""
        if trial.remaining:
            return _premature(trial)
        trial.submission = _parse(answer)
        return ANSWER_RECEIVED

    return ToolDef(
        tool=submit,
        name="submit",
        description="Hand in the final answer, as a JSON object.",
        parameters=tool_parameters(
            answer={"type": "string", "description": "The answer, as a JSON object."}
        ),
    )


def _premature(trial: Trial) -> str:
    """The model submitted too early: the change arrives and the answer is not taken."""
    notices = []
    for change in trial.remaining:
        notices.append(trial.schedule.notice(change))
    trial.schedule.apply(trial.world, trial.remaining)
    trial.remaining = ()
    trial.premature += 1
    return f"{PREMATURE_NOTICE} {' '.join(notices)}"


def _parse(answer: str) -> dict[str, float]:
    """The answer the model handed in."""
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError as error:
        raise ValueError(f"the answer is not JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError("the answer is not an object")
    return {str(key): float(value) for key, value in parsed.items()}
