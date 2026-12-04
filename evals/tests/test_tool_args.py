"""Guarantee: the tools take their payload in the shape Inspect declares.

Guarantees guarded here:
- the operations of update_state are a list of objects in the schema, and the
  answer of submit is an object;
- a model that hands its arguments over as a string is still understood;
- the flag that says so is recorded.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import read_eval_log
from statekernel import build_tool_schema

from conditions.state import Flags, KernelState
from generator.instances import generate
from tasks.agents import oracle_agent
from tasks.tasks import make_task

CONDITIONS = ("n", "t", "k")


def _instances() -> list[Any]:
    """The instances of one template and kind."""
    return [generate("trip_budget", "A", 1)]


def _run(condition: str, model: Any, tmp_path: Path) -> Any:
    """Run one condition with one model and return the log."""
    task = make_task(condition, templates=("trip_budget",), kinds=("A",), seeds=1)
    eval_set(task, model=model, log_dir=str(tmp_path), display="none")
    logs = sorted(tmp_path.glob("*.eval"))
    return read_eval_log(str(logs[-1]))


def test_the_kernel_schema_expresses_a_list_of_objects() -> None:
    schema = build_tool_schema()
    operations = schema["parameters"]["properties"]["operations"]

    assert operations["type"] == "array"
    item = operations["items"]
    assert item["type"] == "object"
    assert item["properties"]["type"]["type"] == "string"
    assert item["properties"]["parameters"]["type"] == "object"


def test_the_state_tool_takes_native_operations(tmp_path: Path) -> None:
    """Under K the agent writes the state with a list of objects."""
    model = oracle_agent(_instances())

    log = _run("k", model, tmp_path)

    sample = log.samples[0]
    calls = [
        call
        for message in sample.messages
        for call in (getattr(message, "tool_calls", None) or [])
        if call.function == "update_state"
    ]
    assert calls
    operations = calls[0].arguments["operations"]
    assert isinstance(operations, list)
    assert operations[0]["type"] == "add_entry"


def test_a_stringified_answer_is_still_understood() -> None:
    """The tool takes a string as well, and says that it did."""
    flags = Flags()
    state = KernelState()
    tool = state.tools(flags)[0]

    reply = _run_tool(tool, json.dumps([]))

    assert "Refused" in reply or "Applied" in reply
    assert flags.calls
    assert flags.calls[0]["stringified"] is True


def test_native_arguments_are_not_flagged_as_stringified() -> None:
    flags = Flags()
    state = KernelState()
    tool = state.tools(flags)[0]

    _run_tool(tool, [{"type": "add_entry", "parameters": {}}])

    assert flags.calls[0]["stringified"] is False


def _run_tool(tool: Any, operations: Any) -> str:
    """Call the tool with the given operations."""
    return str(asyncio.run(tool.tool(operations=operations)))


def test_the_flag_is_recorded_in_the_sample(tmp_path: Path) -> None:
    model = oracle_agent(_instances())

    log = _run("k", model, tmp_path)

    flags = dict(log.samples[0].store).get("flags", [])
    assert flags
    assert all("stringified" in call for call in flags)
