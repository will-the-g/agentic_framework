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

READ_TOOLS: dict[str, tuple[str, str]] = {
    "trip_budget": (
        "list_legs",
        "List the legs of the trip: the price and the number of travellers of each.",
    ),
    "meeting_schedule": (
        "list_people",
        "List the people: the time zone offset of each, the travel time and the deadline.",
    ),
    "shipping_cost": (
        "list_parcels",
        "List the parcels: the weight of each and how many parcels there are.",
    ),
}

PLACE_TOOLS: dict[str, tuple[str, str]] = {
    "trip_budget": ("place_order", "Place the order for a leg of the trip."),
    "meeting_schedule": ("book_slot", "Book the meeting slot."),
    "shipping_cost": ("place_shipment", "Place the shipment."),
}

ITEM_PARAMETER = {
    "type": "string",
    "description": "The item to place: a leg, the slot, or the shipment.",
}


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


def _place_tool(world: World, name: str, description: str) -> ToolDef:
    """The tool that changes the world."""

    async def place(item: str) -> str:
        """Place the item, and say what the world holds now."""
        if item not in world.placed:
            world.placed.append(item)
        return json.dumps({"placed": list(world.placed)})

    return ToolDef(
        tool=place,
        name=name,
        description=description,
        parameters=tool_parameters(item=dict(ITEM_PARAMETER)),
    )
