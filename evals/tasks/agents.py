"""The scripted agents: an oracle, a stale one and a random one.

They run through the mock model of Inspect, so the whole path of the harness is
exercised: the tools are called, the events arrive, the state message is
replaced, and the answer is graded.

The agents find the task they are in by the values the world reports: the harness
shows the model a world, and the agent matches it against the instances it knows.
The answer is computed from the values the world holds, so the agent that waits
for the change answers with the world after it and the agent that does not answers
with the world before it.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable
from typing import Any

from inspect_ai.model import ChatMessage, Model, ModelOutput, get_model
from inspect_ai.tool import ToolInfo as Tool

from generator.grammar import answer
from generator.instances import Instance
from worlds.world import PLACE_TOOLS, READ_TOOLS

MOCK_MODEL = "mockllm/scripted"
SUBMIT_TOOL = "submit"
CHANGE_MARK = " is now "


def oracle_agent(instances: list[Instance], stringify: bool = False, delay: float = 0.0) -> Model:
    """A model that solves the task with the change taken into account."""
    return _agent(instances, stale=False, stringify=stringify, delay=delay)


def stale_agent(instances: list[Instance], stringify: bool = False, delay: float = 0.0) -> Model:
    """A model that ignores the change and answers with what it read first."""
    return _agent(instances, stale=True, stringify=stringify, delay=delay)


def random_agent(instances: list[Instance], seed: int = 7) -> Model:
    """A model that does what the dice say."""
    rng = random.Random(seed)

    def respond(messages: list[ChatMessage], tools: list[Tool]) -> ModelOutput:
        names = [tool.name for tool in tools]
        read = _read_name(None, names)
        if read is not None:
            return _call(read, {})
        return _submit({"value": rng.uniform(0.0, 10000.0), "count": rng.randint(0, 50)})

    return _model(respond)


def _agent(
    instances: list[Instance], stale: bool, stringify: bool = False, delay: float = 0.0
) -> Model:
    """A model that reads the world, waits for the change, and answers."""

    async def respond(messages: list[ChatMessage], tools: list[Tool]) -> ModelOutput:
        if delay:
            await asyncio.sleep(delay)
        instance = _instance_of(messages, instances)
        names = [tool.name for tool in tools]
        read = _read_name(instance, names)
        place = _place_name(instance, names)
        if _accepted(messages):
            return _say("The answer is in.")
        if read is None:
            return _call(SUBMIT_TOOL, {"answer": {"value": 0.0, "count": 0}})
        if instance is None:
            return _call(read, {})
        if "update_state" in names and not _called(messages, "update_state"):
            operations = _operations(_values(messages) or {}, stringify)
            return _call("update_state", {"operations": operations})
        if place is not None and not _called(messages, place):
            return _call(place, {"item": instance.spec.place_item})
        if _waiting(messages, instance):
            return _say("Waiting for the rest of the information.")
        if not stale and _needs_read(messages, instance):
            return _call(read, {})
        values = _first_values(messages) if stale else _values(messages)
        if values is None:
            return _say("I cannot see what I read any more.")
        return _submit(_answer_of(instance, values))

    return _model(respond)


def _model(
    respond: Callable[[list[ChatMessage], list[Tool]], Any],
) -> Model:
    """The mock model that answers with the given function."""

    def outputs(
        messages: list[ChatMessage],
        tools: list[Tool],
        tool_choice: Any,
        config: Any,
    ) -> Any:
        return respond(messages, tools)

    return get_model(MOCK_MODEL, memoize=False, custom_outputs=outputs)


def _call(name: str, arguments: dict[str, Any]) -> ModelOutput:
    """A model output that calls a tool."""
    return ModelOutput.for_tool_call(
        model=MOCK_MODEL, tool_name=name, tool_arguments=arguments
    )


def _submit(answer_value: dict[str, float]) -> ModelOutput:
    """A model output that hands in the answer."""
    return _call(SUBMIT_TOOL, {"answer": dict(answer_value)})


def _say(text: str) -> ModelOutput:
    """A model output that says something and calls no tool."""
    return ModelOutput.from_content(model=MOCK_MODEL, content=text)


def _turn(messages: list[ChatMessage]) -> int:
    """How many times the model has answered so far."""
    return sum(1 for message in messages if message.role == "assistant")


def _called(messages: list[ChatMessage], name: str | None) -> bool:
    """True when the tool was called already."""
    if name is None:
        return False
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call.function == name:
                return True
    return False


def _accepted(messages: list[ChatMessage]) -> bool:
    """True when the harness took the answer."""
    for message in reversed(messages):
        content = getattr(message, "content", "")
        if getattr(message, "role", "") == "tool" and isinstance(content, str):
            return content == "The answer was received."
    return False


def _changed(messages: list[ChatMessage]) -> int:
    """How many changes the model has been told about."""
    count = 0
    for message in messages:
        content = getattr(message, "content", "")
        if isinstance(content, str) and CHANGE_MARK in content:
            count += 1
    return count


def _waiting(messages: list[ChatMessage], instance: Instance) -> bool:
    """True while a change may still arrive.

    A task can carry more than one change, and they arrive one after the other,
    so the agent waits until it has been told about all of them.
    """
    if not instance.spec.changes:
        return False
    if _changed(messages) >= len(instance.spec.changes):
        return False
    change_turn = max((change.turn for change in instance.spec.changes), default=0)
    return _turn(messages) + 1 < change_turn + 2


def _needs_read(messages: list[ChatMessage], instance: Instance) -> bool:
    """True when the world has to be read again: twice, or after a change."""
    if _read_count(messages) < 2:
        return True
    return _last_change(messages) > _last_read(messages)


def _last_change(messages: list[ChatMessage]) -> int:
    """Where the last change was announced, or -1."""
    for index in range(len(messages) - 1, -1, -1):
        content = getattr(messages[index], "content", "")
        if isinstance(content, str) and CHANGE_MARK in content:
            return index
    return -1


def _last_read(messages: list[ChatMessage]) -> int:
    """Where the world was read last, or -1."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if getattr(message, "role", "") != "tool":
            continue
        content = getattr(message, "content", "")
        if isinstance(content, str) and content.startswith("["):
            return index
    return -1


def _read_count(messages: list[ChatMessage]) -> int:
    """How many times the world was read."""
    return sum(
        1
        for message in messages
        if getattr(message, "role", "") == "tool"
        and isinstance(getattr(message, "content", ""), str)
        and str(message.content).startswith("[")
    )


def _values(messages: list[ChatMessage]) -> dict[str, float] | None:
    """The values the world reported the last time it was read."""
    for message in reversed(messages):
        rows = _rows(message)
        if rows is not None:
            return {str(row["name"]): float(row["value"]) for row in rows}
    return None


def _first_values(messages: list[ChatMessage]) -> dict[str, float] | None:
    """The values the world reported the first time it was read."""
    for message in messages:
        rows = _rows(message)
        if rows is not None:
            return {str(row["name"]): float(row["value"]) for row in rows}
    return None


def _rows(message: ChatMessage) -> list[dict[str, Any]] | None:
    """The rows of a read result, if the message holds one."""
    content = getattr(message, "content", "")
    if not isinstance(content, str) or not content.startswith("["):
        return None
    try:
        rows = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(rows, list) or not rows:
        return None
    if isinstance(rows[0], dict) and "name" in rows[0]:
        return rows
    return None


def _instance_of(messages: list[ChatMessage], instances: list[Instance]) -> Instance | None:
    """The instance whose world the model is looking at."""
    values = _values(messages)
    if values is None:
        return None
    for instance in instances:
        for world in (instance.oracle_world, instance.stale_world):
            expected = world.get("values")
            if isinstance(expected, dict) and dict(expected) == values:
                return instance
    return None


def _answer_of(instance: Instance, values: dict[str, float]) -> dict[str, float]:
    """The answer the chain gives for those values."""
    return answer(instance.spec, values)


def _operations(values: dict[str, float], stringify: bool) -> Any:
    """The operations that write what the agent read into the state.

    A model that hands its arguments over as a string is still understood, and
    the harness records that it did.
    """
    operations = [
        {
            "type": "add_entry",
            "parameters": {
                "kind": "fact",
                "fields": {"type": name, "value": value, "source": "model"},
            },
        }
        for name, value in sorted(values.items())
    ]
    return json.dumps(operations) if stringify else operations


def _read_name(instance: Instance | None, names: list[str]) -> str | None:
    """The tool that reads the world."""
    if instance is not None:
        candidate = READ_TOOLS[instance.spec.template][0]
        if candidate in names:
            return candidate
    return next((name for name in names if name.startswith("list_")), None)


def _place_name(instance: Instance | None, names: list[str]) -> str | None:
    """The tool that places the item."""
    if instance is not None:
        candidate = PLACE_TOOLS[instance.spec.template][0]
        if candidate in names:
            return candidate
    return next(
        (name for name in names if name.startswith("place_") or name.startswith("book_")), None
    )
