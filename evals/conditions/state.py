"""The state each condition keeps.

N keeps nothing. T keeps a list of todos and a list of notes. K keeps a kernel
node, written through the tool the model is offered.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from inspect_ai.tool import ToolDef
from statekernel import Node, Runtime, build_tool_schema, handle_update_state

from worlds.world import tool_parameters

TODO_PARAMETER = {"type": "string", "description": "The todos, one per line."}
NOTE_PARAMETER = {"type": "string", "description": "The line to add to the notes."}
OPERATIONS_PARAMETER = {
    "type": "string",
    "description": "The operations to apply, as a JSON list.",
}


@dataclass
class NoState:
    """Condition N: the model keeps nothing of its own."""

    name: str = "n"

    def tools(self) -> list[ToolDef]:
        """No tools of its own."""
        return []

    def text(self) -> str | None:
        """Nothing is shown to the model."""
        return None


@dataclass
class NoteState:
    """Condition T: a list of todos and a list of notes."""

    name: str = "t"
    todos: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def tools(self) -> list[ToolDef]:
        """The two tools that hold the notes."""
        return [_todos_tool(self), _notes_tool(self)]

    def text(self) -> str | None:
        """The todos and the notes, as one block of text."""
        todos = "\n".join(f"- {todo}" for todo in self.todos) or "(none)"
        notes = "\n".join(self.notes) or "(none)"
        return f"TODOS:\n{todos}\n\nNOTES:\n{notes}"


@dataclass
class KernelState:
    """Condition K: a kernel node, written through the update_state tool."""

    name: str = "k"
    runtime: Runtime = field(default_factory=lambda: Runtime(Node(partition_id="root")))

    def tools(self) -> list[ToolDef]:
        """The tool that writes to the kernel."""
        return [_update_state_tool(self)]

    def text(self) -> str | None:
        """The rendered state of the kernel."""
        return str(self.runtime.render_prompt())


CONDITION_STATES: dict[str, Any] = {
    "n": NoState,
    "t": NoteState,
    "k": KernelState,
}


def _todos_tool(state: NoteState) -> ToolDef:
    """The tool that replaces the todo list."""

    async def write_todos(todos: str) -> str:
        """Replace the list of what is left to do."""
        state.todos = [line for line in todos.splitlines() if line.strip()]
        return json.dumps({"todos": state.todos})

    return ToolDef(
        tool=write_todos,
        name="write_todos",
        description="Replace the list of what is left to do.",
        parameters=tool_parameters(todos=dict(TODO_PARAMETER)),
    )


def _notes_tool(state: NoteState) -> ToolDef:
    """The tool that adds a line to the notes."""

    async def append_note(note: str) -> str:
        """Add one line to the notes."""
        state.notes.append(note)
        return json.dumps({"notes": state.notes})

    return ToolDef(
        tool=append_note,
        name="append_note",
        description="Add one line to the notes.",
        parameters=tool_parameters(note=dict(NOTE_PARAMETER)),
    )


def _update_state_tool(state: KernelState) -> ToolDef:
    """The tool that writes to the kernel, with the schema of the kernel."""

    async def update_state(operations: str) -> str:
        """Apply the operations to the recorded state."""
        arguments: dict[str, Any] = {"operations": _operations(operations)}
        reply = handle_update_state(state.runtime, arguments, f"p{state.runtime.node.version + 1}")
        return str(reply.text)

    schema = build_tool_schema()
    return ToolDef(
        tool=update_state,
        name=schema["name"],
        description=schema["description"],
        parameters=tool_parameters(operations=dict(OPERATIONS_PARAMETER)),
    )


def _operations(raw: str) -> list[dict[str, Any]]:
    """The operations in the argument of the tool."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"the operations are not JSON: {error}") from error
    if not isinstance(parsed, list):
        raise ValueError("the operations are not a list")
    return parsed

