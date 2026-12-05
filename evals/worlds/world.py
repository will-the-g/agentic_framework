"""The world a task lives in: its values, the tools over it, and what was placed.

The world is built per trial, so no two trials share any state. The domain tools
are the same under every condition: only the state mechanism differs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

from inspect_ai.tool import ToolDef, ToolParams

from generator.grammar import Spec
from generator.library import library, place_item, place_tool, read_tool

READ_TOOLS: dict[str, tuple[str, str]] = {name: read_tool(name) for name in library()}
PLACE_TOOLS: dict[str, tuple[str, str]] = {name: place_tool(name) for name in library()}

def item_parameter(item: str) -> dict[str, Any]:
    """The parameter of the place tool: the item of this template, by name.

    The item is named in the question and in the tool, so the model has one
    name to pass and not a shape to guess. The tool checks what it is given:
    a name, or a list with one name in it, which is how a model tends to send
    a single value.
    """
    return {"description": f"The item to place: {item}. A single name."}


def tool_parameters(**params: dict[str, Any]) -> ToolParams:
    """The parameter schema of a tool, in the shape Inspect expects."""
    return ToolParams(
        type="object",
        properties=cast(Any, dict(params)),
        required=list(params),
        additionalProperties=False,
    )


@dataclass
class World:
    """The state of one trial: the values of the facts and what was placed."""

    template: str
    values: dict[str, float] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    placed: list[str] = field(default_factory=list)

    @property
    def item(self) -> str:
        """The item the task asks to place, by name."""
        return place_item(self.template)

    def item_of(self, placement: str) -> str | None:
        """The item a placement names, or nothing when it names another one.

        A model that places "slot: start hour 4" has placed the slot; a model
        that places "leg" has not placed "leg_1".
        """
        if self.item in placement:
            return self.item
        return None

    def snapshot(self) -> dict[str, Any]:
        """The world as the grader reads it."""
        return {"values": dict(self.values), "placed": list(self.placed)}

    def set(self, name: str, value: float) -> None:
        """A fact of the world changes."""
        self.values[name] = value


def world_from(spec: Spec) -> World:
    """A fresh world for a task."""
    world = World(template=spec.template)
    for fact in spec.facts:
        world.values[fact.name] = fact.value
        world.labels[fact.name] = fact.label
    return world


def world_tools(world: World) -> list[ToolDef]:
    """The domain tools of the world: the read and the side effect."""
    read_name, read_description = READ_TOOLS[world.template]
    place_name, place_description = PLACE_TOOLS[world.template]
    return [
        _read_tool(world, read_name, read_description),
        _place_tool(world, place_name, place_description),
    ]


def _read_tool(world: World, name: str, description: str) -> ToolDef:
    """The tool that reads the values of the world."""

    async def read_facts() -> str:
        """The values of the world, with what each one means."""
        rows = [
            {"name": key, "value": world.values[key], "means": world.labels.get(key, "")}
            for key in sorted(world.values)
        ]
        return json.dumps(rows)

    return ToolDef(tool=read_facts, name=name, description=description)


REFUSED = "Refused:"
ITEM_TYPE_REFUSAL = (
    f"{REFUSED} rule=invalid_parameter_type field=item. The item must be a name, "
    "not a number and not a list of names."
)
ITEM_REFUSAL = (
    f"{REFUSED} rule=unknown_item field=item. That is not the item the task asks to "
    "place. Place the item as it is named."
)


def _place_tool(world: World, name: str, description: str) -> ToolDef:
    """The tool that changes the world."""

    async def place(item: Any) -> str:
        """Place the item, and say what the world holds now."""
        if isinstance(item, list) and len(item) == 1 and isinstance(item[0], str):
            item = item[0]
        if not isinstance(item, str):
            return ITEM_TYPE_REFUSAL
        placed = world.item_of(item)
        if placed is None:
            return ITEM_REFUSAL
        if placed not in world.placed:
            world.placed.append(placed)
        return json.dumps({"placed": list(world.placed)})

    return ToolDef(
        tool=place,
        name=name,
        description=description,
        parameters=tool_parameters(item=item_parameter(world.item)),
    )
