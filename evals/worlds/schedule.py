"""The schedule of events: when a change arrives, and how it reaches the model.

A change fires after a fixed number of model turns, set so that the model still
has enough turns left to recompute what the change touched. A change that arrives
through a tool result comes as the notice of that tool; one that arrives from the
user comes as a message.
"""

from __future__ import annotations

from dataclasses import dataclass

from generator.grammar import Change
from worlds.world import World

TOOL_NOTICE = "A tool result changed something: {text}."


@dataclass
class Schedule:
    """The changes of a task, in the order they arrive."""

    changes: tuple[Change, ...]

    def due(self, turn: int) -> tuple[Change, ...]:
        """The changes that arrive on the given turn."""
        return tuple(change for change in self.changes if change.turn == turn)

    def pending(self, turn: int) -> tuple[Change, ...]:
        """The changes that have not arrived yet."""
        return tuple(change for change in self.changes if change.turn > turn)

    def apply(self, world: World, changes: tuple[Change, ...]) -> None:
        """The changes reach the world."""
        for change in changes:
            world.set(change.fact, change.value)

    def notice(self, change: Change) -> str:
        """The text of a change, in the channel it arrives through."""
        if change.channel == "tool":
            return TOOL_NOTICE.format(text=change.text)
        return f"New information: {change.text}."
