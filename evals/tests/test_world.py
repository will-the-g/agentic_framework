"""Guarantee: the tools of the world check what they are given.

Guarantees guarded here:
- the place tool refuses an item that is not a string, and the world holds
  nothing when it refuses;
- the refusal names the rule and the field, like the refusals of the kernel;
- the read tool needs no arguments.
"""

from __future__ import annotations

import asyncio
from typing import Any

from generator.instances import generate
from worlds.world import world_from, world_tools


def _place(world: Any) -> Any:
    """The tool that changes the world."""
    tools = world_tools(world)
    return next(tool for tool in tools if tool.name.startswith(("place_", "book_")))


def test_the_place_tool_refuses_an_item_that_is_not_a_string() -> None:
    world = world_from(generate("trip_budget", "A", 1).spec)
    tool = _place(world)

    answer = asyncio.run(tool.tool(item=["leg_1"]))

    assert str(answer).startswith("Refused:")
    assert "rule=invalid_parameter_type" in str(answer)
    assert "field=item" in str(answer)
    assert world.placed == []


def test_the_place_tool_takes_the_item_it_is_given() -> None:
    world = world_from(generate("trip_budget", "A", 1).spec)
    tool = _place(world)

    answer = asyncio.run(tool.tool(item="leg_1"))

    assert "leg_1" in str(answer)
    assert world.placed == ["leg_1"]


def test_the_read_tool_needs_no_arguments() -> None:
    world = world_from(generate("trip_budget", "A", 1).spec)
    tools = world_tools(world)
    read = next(tool for tool in tools if tool.name.startswith("list_"))

    assert read.parameters.required == []
