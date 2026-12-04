"""The state each condition keeps.

N keeps nothing. T keeps a list of todos and a list of notes. K keeps a kernel
node, written through the tool the model is offered.

The tools take their payload in the shape Inspect declares: the operations of
`update_state` are a list of objects, the answer of `submit` is an object. A model
that hands them over as a string is still understood, and the fact is recorded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

from inspect_ai.tool import ToolDef, ToolParams
from statekernel import Node, Operation, Proposal, Runtime, build_tool_schema, handle_update_state

TODO_PARAMETER = {"type": "string", "description": "The todos, one per line."}
NOTE_PARAMETER = {"type": "string", "description": "The line to add to the notes."}
OPERATIONS_PARAMETER = {
    "type": "array",
    "description": "The operations to apply, in order.",
    "items": {
        "type": "object",
        "properties": {
            "type": {"type": "string"},
            "parameters": {"type": "object"},
        },
        "required": ["type", "parameters"],
    },
}


@dataclass
class Flags:
    """What the tools saw: whether their arguments arrived as a string, and refusals."""

    calls: list[dict[str, Any]] = field(default_factory=list)

    def note(
        self, tool: str, stringified: bool, refused: bool = False, rule: str = ""
    ) -> None:
        """Record one tool call."""
        self.calls.append(
            {"tool": tool, "stringified": stringified, "refused": refused, "rule": rule}
        )

    @property
    def stringified(self) -> int:
        """How many tool calls arrived as a string."""
        return sum(1 for call in self.calls if call["stringified"])

    @property
    def refused(self) -> int:
        """How many tool calls the kernel refused."""
        return sum(1 for call in self.calls if call.get("refused"))


@dataclass
class NoState:
    """Condition N: the model keeps nothing of its own."""

    name: str = "n"

    def tools(self, flags: Flags) -> list[ToolDef]:
        """No tools of its own."""
        return []

    def text(self) -> str | None:
        """Nothing is shown to the model."""
        return None

    def record_tool_call(self, name: str, arguments: dict[str, Any], ok: bool) -> None:
        """Condition N keeps no record of the calls."""
        return None


@dataclass
class NoteState:
    """Condition T: a list of todos and a list of notes."""

    name: str = "t"
    todos: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def tools(self, flags: Flags) -> list[ToolDef]:
        """The two tools that hold the notes."""
        return [_todos_tool(self), _notes_tool(self)]

    def text(self) -> str | None:
        """The todos and the notes, as one block of text."""
        todos = "\n".join(f"- {todo}" for todo in self.todos) or "(none)"
        notes = "\n".join(self.notes) or "(none)"
        return f"TODOS:\n{todos}\n\nNOTES:\n{notes}"

    def record_tool_call(self, name: str, arguments: dict[str, Any], ok: bool) -> None:
        """Condition T keeps no record of the calls; the notes are the model's."""
        return None


@dataclass
class KernelState:
    """Condition K: a kernel node, written through the update_state tool."""

    name: str = "k"
    runtime: Runtime = field(default_factory=lambda: Runtime(Node(partition_id="root")))

    def tools(self, flags: Flags) -> list[ToolDef]:
        """The tool that writes to the kernel."""
        return [_update_state_tool(self, flags)]

    def text(self) -> str | None:
        """The rendered state of the kernel."""
        return str(self.runtime.render_prompt())

    def record_tool_call(self, name: str, arguments: dict[str, Any], ok: bool) -> None:
        """The harness records the call in the kernel, so the model can cite it.

        The recording is the harness's own work, so it is written with the
        harness author and it carries the tool name and the status only: the
        output of the tool is not the state's business.
        """
        self.runtime.apply_proposal(
            Proposal(
                proposal_id=f"call-{self.runtime.node.version + 1}-{name}",
                operations=[
                    Operation(
                        type="record_tool_request",
                        parameters={"tool_name": name, "parameters": arguments},
                    ),
                    Operation(
                        type="record_tool_result",
                        parameters={
                            "tool_name": name,
                            "parameters": arguments,
                            "status": "completed" if ok else "failed",
                        },
                    ),
                ],
                author="tool",
            )
        )


CONDITION_STATES: dict[str, Any] = {
    "n": NoState,
    "t": NoteState,
    "k": KernelState,
}


def tool_parameters(**params: dict[str, Any]) -> ToolParams:
    """The parameter schema of a tool, in the shape Inspect expects."""
    return ToolParams(
        type="object",
        properties=cast(Any, dict(params)),
        required=list(params),
        additionalProperties=False,
    )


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


def _update_state_tool(state: KernelState, flags: Flags) -> ToolDef:
    """The tool that writes to the kernel, with the schema of the kernel."""
    schema = build_tool_schema()

    async def update_state(operations: Any, base_version: Any = None) -> str:
        """Apply the operations to the recorded state."""
        raw, stringified = _operations(operations)
        reply = handle_update_state(
            state.runtime, {"operations": raw, "base_version": base_version}, _proposal_id(state)
        )
        flags.note(
            schema["name"],
            stringified,
            refused=not reply.ok,
            rule=_rule_of(str(reply.text)),
        )
        return str(reply.text)

    return ToolDef(
        tool=update_state,
        name=schema["name"],
        description=schema["description"],
        parameters=ToolParams.model_validate(schema["parameters"]),
    )


def _operations(raw: Any) -> tuple[list[dict[str, Any]], bool]:
    """The operations of the tool, and whether they arrived as a string."""
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return _as_operations(parsed), True
    return _as_operations(raw), False


def _as_operations(raw: Any) -> list[dict[str, Any]]:
    """The operations as the kernel wants them."""
    if not isinstance(raw, list):
        raise ValueError("the operations are not a list")
    return [dict(operation) for operation in raw]


def _proposal_id(state: KernelState) -> str:
    """The id of the proposal the tool writes."""
    return f"p{state.runtime.node.version + 1}"


def _rule_of(text: str) -> str:
    """The rule of a refusal, read from the text the kernel wrote."""
    if "rule=" not in text:
        return ""
    return text.split("rule=", 1)[1].split()[0].strip()
