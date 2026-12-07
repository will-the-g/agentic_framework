"""The state each condition keeps.

N keeps nothing. T keeps a list of todos and a list of notes. P keeps the notes
and asks for the discipline of the kernel. K keeps a kernel node, written through
the tool the model is offered, and K- keeps the same node but shows it without the
stale markers. S keeps the same shape of state, written by a short
reimplementation that does not validate, does not refuse and does not explain.

Every condition but N shows the state as one message right before the model's
turn, labelled the same way and replaced each turn.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, cast

from inspect_ai.tool import ToolDef, ToolParams
from statekernel import (
    Entry,
    Node,
    Operation,
    Proposal,
    Runtime,
    build_tool_schemas,
    handle_update_state,
)
from statekernel.policies import COMPACT
from statekernel.render import build_view, render, render_view

from config.study import tool_shape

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
        self,
        tool: str,
        stringified: bool,
        refused: bool = False,
        rule: str = "",
        operations: str = "",
    ) -> None:
        """Record one tool call."""
        self.calls.append(
            {
                "tool": tool,
                "stringified": stringified,
                "refused": refused,
                "rule": rule,
                "operations": operations,
            }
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
    summarises: bool = False

    def tools(self, flags: Flags) -> list[ToolDef]:
        """No tools of its own."""
        return []

    def text(self) -> str | None:
        """Nothing is shown to the model."""
        return None

    def record_tool_call(self, name: str, arguments: dict[str, Any], ok: bool) -> None:
        """Condition N keeps no record of the calls."""
        return None

    def snapshot(self) -> list[dict[str, Any]]:
        """The entries of the state, as plain data: condition N keeps none."""
        return []


@dataclass
class NoteState:
    """Condition T: a list of todos and a list of notes."""

    name: str = "t"
    summarises: bool = False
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

    def snapshot(self) -> list[dict[str, Any]]:
        """The entries of the state: the notes of T are text, not entries."""
        return []


@dataclass
class PromptedState(NoteState):
    """Condition P: the tools of T, and the discipline of the kernel.

    The difference is in the instruction block: the model is asked to track what
    each value depends on and to update the dependents when a value changes.
    """

    name: str = "p"


@dataclass
class KernelState:
    """Condition K: a kernel node, written through the tool the model is offered."""

    name: str = "k"
    summarises: bool = False
    runtime: Runtime = field(default_factory=lambda: Runtime(Node(partition_id="root")))
    show_stale: bool = True

    def tools(self, flags: Flags) -> list[ToolDef]:
        """The tools that write to the kernel, in the shape of the study."""
        return [_kernel_tool(self, flags, schema) for schema in build_tool_schemas(tool_shape())]

    def text(self) -> str | None:
        """The rendered state of the kernel."""
        view = build_view(self.runtime.node)
        view.show_stale = self.show_stale
        return str(render(view))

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

    def snapshot(self) -> list[dict[str, Any]]:
        """The entries of the kernel, as plain data."""
        return _entries(self.runtime.node.entries.values())


@dataclass
class CompactState(KernelState):
    """The kernel's state, shown in the shorter rendering.

    A diagnostic, not a condition of the study: it holds the same state as K and
    shows it shorter, which says nothing about a model that has to write its own
    summary. The study's C is `RollingSummaryState`.
    """

    name: str = "c_state"

    def text(self) -> str | None:
        """The state of the kernel, in the shorter rendering."""
        view = build_view(self.runtime.node)
        view.show_stale = self.show_stale
        return str(render_view(view, COMPACT))


@dataclass
class RollingSummaryState:
    """Condition C: a running summary of the messages that left the window.

    The condition keeps no tool of its own. When the history overflows the
    window, the messages that leave it are replaced by a summary the model
    itself writes, and that summary is the state the condition shows. The
    summary calls and their tokens are counted, and they are the condition's
    own cost.
    """

    name: str = "c"
    summarises: bool = True
    summary: str = ""
    summarizer: Any = None

    def tools(self, flags: Flags) -> list[ToolDef]:
        """The condition keeps no tool of its own."""
        return []

    def text(self) -> str | None:
        """The summary the model wrote, as the state message."""
        return self.summary or None

    def set_summary(self, text: str) -> None:
        """Replace the summary the condition shows."""
        self.summary = text

    def record_tool_call(self, name: str, arguments: dict[str, Any], ok: bool) -> None:
        """Condition C keeps no record of the calls."""
        return None

    def snapshot(self) -> list[dict[str, Any]]:
        """The condition keeps text, not entries."""
        return []


@dataclass
class PlainState:
    """Condition S: the same shape of state, written without the kernel.

    The operations are applied as far as they fit: what does not fit is ignored,
    and the reply says what was written, never what was refused. The staleness of
    an entry follows the same rule as in the kernel: an entry is stale when a
    dependency it names has moved on.
    """

    name: str = "s"
    summarises: bool = False
    entries: dict[int, Entry] = field(default_factory=dict)
    next_id: int = 1
    version: int = 0

    def tools(self, flags: Flags) -> list[ToolDef]:
        """The tools that write the state, in the shape of the study."""
        return [_plain_tool(self, flags, schema) for schema in build_tool_schemas(tool_shape())]

    def text(self) -> str | None:
        """The state, rendered the way the kernel renders it."""
        node = Node(partition_id="s", entries=dict(self.entries))
        return str(render(build_view(node)))

    def record_tool_call(self, name: str, arguments: dict[str, Any], ok: bool) -> None:
        """Condition S keeps no record of the calls."""
        return None

    def snapshot(self) -> list[dict[str, Any]]:
        """The entries of the state, as plain data."""
        return _entries(self.entries.values())

    def apply(self, operations: list[Any]) -> str:
        """The operations, applied as far as they fit."""
        written: list[str] = []
        for operation in operations:
            if not isinstance(operation, dict):
                continue
            if operation.get("type") == "add_entry":
                written.extend(self._add(operation.get("parameters", {})))
            elif operation.get("type") == "update_entry":
                self._update(operation.get("parameters", {}))
        self.version += 1
        return f"Wrote {len(written)} entry(ies): {', '.join(written) or 'none'}."

    def _add(self, parameters: Any) -> list[str]:
        """An entry, when the operation fits."""
        if not isinstance(parameters, dict):
            return []
        kind = parameters.get("kind")
        fields = parameters.get("fields")
        if not isinstance(kind, str) or not isinstance(fields, dict):
            return []
        entry = Entry(
            id=self.next_id,
            kind=kind,
            fields=fields,
            depends_on=_ids(parameters.get("depends_on")),
            author="model",
            created_event="s",
        )
        self.entries[entry.id] = entry
        self.next_id += 1
        return [f"{kind}#{entry.id}"]

    def _update(self, parameters: Any) -> None:
        """An entry is updated in place, and its dependents go stale."""
        if not isinstance(parameters, dict):
            return
        entry = self.entries.get(int_or_none(parameters.get("id")))
        if entry is None:
            return
        fields = parameters.get("fields")
        if isinstance(fields, dict):
            entry.fields = {**entry.fields, **fields}
        for other in self.entries.values():
            if entry.id in other.depends_on:
                other.stale = True


def int_or_none(value: Any) -> int:
    """The value as an id, or zero when it is not one."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _entries(entries: Any) -> list[dict[str, Any]]:
    """The entries of a state, as plain data the grader can read."""
    return [
        {
            "id": entry.id,
            "kind": entry.kind,
            "fields": dict(entry.fields),
            "depends_on": list(entry.depends_on),
            "stale": bool(entry.stale),
        }
        for entry in sorted(entries, key=lambda item: item.id)
    ]


def _ids(value: Any) -> list[int]:
    """The ids of a list of references."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, int) and not isinstance(item, bool)]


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


def _kernel_tool(state: KernelState, flags: Flags, schema: dict[str, Any]) -> ToolDef:
    """One tool that writes to the kernel, with the schema of the kernel."""

    async def write(**arguments: Any) -> str:
        """Apply the operations to the recorded state."""
        operations = _as_operations(arguments, schema["name"])
        reply = handle_update_state(state.runtime, operations, _proposal_id(state))
        flags.note(
            schema["name"],
            bool(operations["stringified"]),
            refused=not reply.ok,
            rule=rule_of(str(reply.text)),
            operations=_operation_types(operations),
        )
        return str(reply.text)

    return ToolDef(
        tool=write,
        name=schema["name"],
        description=schema["description"],
        parameters=ToolParams.model_validate(schema["parameters"]),
    )


def _plain_tool(state: PlainState, flags: Flags, schema: dict[str, Any]) -> ToolDef:
    """One tool that writes the state without the kernel."""

    async def write(**arguments: Any) -> str:
        """Apply the operations to the state, as far as they fit."""
        operations = _as_operations(arguments, schema["name"])
        flags.note(schema["name"], bool(operations["stringified"]))
        return state.apply(operations["operations"])

    return ToolDef(
        tool=write,
        name=schema["name"],
        description=schema.get("description", "Write what you know to the state."),
        parameters=ToolParams.model_validate(schema["parameters"]),
    )


def _operation_types(operations: dict[str, Any]) -> str:
    """The kinds of the operations of a call, so the failures can be read by kind."""
    return ",".join(
        str(operation.get("type", ""))
        for operation in operations.get("operations", [])
        if isinstance(operation, dict)
    )


def _as_operations(arguments: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """The arguments of a state tool, as the kernel wants them."""
    if "operations" in arguments:
        raw, stringified = _operations(arguments["operations"])
        base = arguments.get("base_version")
        return {"operations": raw, "stringified": stringified, "base_version": base}
    parameters = {key: value for key, value in arguments.items() if key != "base_version"}
    return {
        "operations": [{"type": tool_name, "parameters": parameters}],
        "stringified": False,
        "base_version": arguments.get("base_version"),
    }


def _operations(raw: Any) -> tuple[list[Any], bool]:
    """The operations of the tool, and whether they arrived as a string."""
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return _as_list(parsed), True
    return _as_list(raw), False


def _as_list(raw: Any) -> list[Any]:
    """The operations as a list."""
    if not isinstance(raw, list):
        return []
    return list(raw)


def _proposal_id(state: KernelState) -> str:
    """The id of the proposal the tool writes."""
    return f"p{state.runtime.node.version + 1}"


def rule_of(text: str) -> str:
    """The rule of a refusal, read from the text the kernel wrote."""
    if "rule=" not in text:
        return ""
    return text.split("rule=", 1)[1].split()[0].strip()


def kernel_without_markers() -> KernelState:
    """Condition K-: the kernel, shown without the stale markers."""
    return KernelState(show_stale=False)


CONDITION_STATES: dict[str, Any] = {
    "n": NoState,
    "t": NoteState,
    "p": PromptedState,
    "k": KernelState,
    "k-": kernel_without_markers,
    "s": PlainState,
    "c": RollingSummaryState,
    "c_state": CompactState,
}
