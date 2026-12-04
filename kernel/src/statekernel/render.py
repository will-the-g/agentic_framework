"""Pure reads over a node: the prompt view, the prompt text and the version summaries.

Nothing here modifies a node, and nothing here reaches into the runtime.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .kinds import FACT, GOAL, TASK
from .models import (
    RECORD_TOOL_RESULT,
    Entry,
    Event,
    EventResult,
    Node,
    PromptView,
    Rejection,
    ToolResult,
    VersionSummary,
    canonical_json,
)

RECENT_LIMIT = 5
TOOL_RESULT_LIMIT = 10

LineBuilder = Callable[[Entry, PromptView], str]


@dataclass(frozen=True)
class RenderFormat:
    """How one rendering style writes an entry."""

    goal: LineBuilder
    fact: LineBuilder
    task: LineBuilder


def build_view(node: Node) -> PromptView:
    """Project a node into the sections a prompt needs."""
    return PromptView(
        partition_id=node.partition_id,
        current_version=node.version,
        active_goals=_select(node, GOAL, ("active",)),
        relevant_facts=_select(node, FACT, ()),
        queued_tasks=_select(node, TASK, ("pending", "in_progress")),
        recent_operations=recent_versions(node, RECENT_LIMIT),
        tool_results=recent_tool_results(node),
        entry_validities={
            entry_id: entry.validity for entry_id, entry in node.entries.items()
        },
    )


def recent_tool_results(node: Node) -> list[ToolResult]:
    """The most recent tool results, oldest first.

    The id of a result is what a fact with a tool source has to name, so the view
    carries it: the model cannot otherwise know it.
    """
    events = [event for event in node.events if event.type == RECORD_TOOL_RESULT]
    return [_tool_result(event) for event in events[-TOOL_RESULT_LIMIT:]]


def _tool_result(event: Event) -> ToolResult:
    """The record of one tool result: its id, the tool and the status."""
    parameters = event.operation.get("parameters")
    values = parameters if isinstance(parameters, dict) else {}
    return ToolResult(
        event_id=event.event_id,
        tool_name=str(values.get("tool_name", "")),
        status=str(values.get("status", "")),
    )


def render(view: PromptView) -> str:
    """The annotated rendering of a prompt view."""
    return render_view(view, ANNOTATED)


def render_view(view: PromptView, format: RenderFormat) -> str:
    """Render a prompt view in one style."""
    lines: list[str] = ["SYSTEM STATE", f"Current Version: {view.current_version}", ""]
    lines.extend(_section("ACTIVE GOALS", _lines(format.goal, view.active_goals, view)))
    lines.extend(_section("RELEVANT FACTS", _lines(format.fact, view.relevant_facts, view)))
    lines.extend(_section("QUEUED TASKS", _lines(format.task, view.queued_tasks, view)))
    if view.tool_results:
        lines.extend(
            _section(
                "RECORDED TOOL RESULTS",
                [_tool_result_line(result) for result in view.tool_results],
            )
        )
    lines.extend(
        _section(
            "RECENT APPLIED OPERATIONS (Summary)",
            [_version_line(summary) for summary in view.recent_operations],
        )
    )
    return "\n".join(lines).strip()


def _lines(builder: LineBuilder, entries: list[Entry], view: PromptView) -> list[str]:
    """The lines of one section."""
    return [builder(entry, view) for entry in entries]


def version_summary(node: Node, version_id: int) -> VersionSummary:
    """What happened in one version of a node."""
    if version_id not in node.version_index:
        raise Rejection(
            "read",
            "unknown_version",
            f"version {version_id} does not exist",
            field="version",
            expected=f"one of {sorted(node.version_index)}",
        )
    return VersionSummary(version_id=version_id, result=_version_result(node, version_id))


def recent_versions(node: Node, n: int = RECENT_LIMIT) -> list[VersionSummary]:
    """The most recent versions of a node, newest first."""
    if n <= 0:
        return []
    versions = sorted(v for v in node.version_index if v > 0)[-n:]
    return [version_summary(node, version_id) for version_id in reversed(versions)]


def _select(node: Node, kind: str, statuses: tuple[str, ...]) -> list[Entry]:
    """The entries of one kind that are valid and in one of the statuses."""
    selected: list[Entry] = []
    for entry_id in sorted(node.entries):
        entry = node.entries[entry_id]
        if entry.kind != kind or entry.validity != "valid":
            continue
        if statuses and entry.fields.get("status") not in statuses:
            continue
        selected.append(entry)
    return selected


def _version_result(node: Node, version_id: int) -> EventResult:
    """The outcome of the events of one version."""
    results = [event.result for event in node.events if event.version_id == version_id]
    if "error_detected" in results:
        return "error_detected"
    if "conflict" in results:
        return "conflict"
    return "success"


def _section(title: str, items: list[str]) -> list[str]:
    return [title, *(items or ["(none)"]), ""]


def _goal_line(entry: Entry, view: PromptView) -> str:
    return (
        f"Goal (ID: {entry.id}, Priority: {entry.fields.get('priority', '')}): "
        f"{entry.fields.get('description', '')}"
        f"{stale_marker(entry, view.entry_validities, view.show_stale)}"
    )


def _fact_line(entry: Entry, view: PromptView) -> str:
    return (
        f"Fact (ID: {entry.id}, source: {entry.fields.get('source', '')}): "
        f"{value_text(entry.fields.get('value'))}"
        f"{stale_marker(entry, view.entry_validities, view.show_stale)}"
    )


def _task_line(entry: Entry, view: PromptView) -> str:
    return (
        f"Task (ID: {entry.id}, Goal ID: {entry.fields.get('goal_id', '')}, "
        f"assigned to {entry.fields.get('assigned_to', '')}, "
        f"status: {entry.fields.get('status', '')}): {entry.fields.get('description', '')}"
        f"{stale_marker(entry, view.entry_validities, view.show_stale)}"
    )


def _version_line(summary: VersionSummary) -> str:
    return f"- version {summary.version_id} result: {summary.result}"


def _tool_result_line(result: ToolResult) -> str:
    """The line of one tool result: the id a fact may name, the tool and the status."""
    return f"{result.event_id} {result.tool_name} {result.status}"


def stale_marker(entry: Entry, validities: dict[int, str], show_stale: bool = True) -> str:
    """The marker naming the dependencies of a stale entry that have changed.

    The markers can be left out, for the condition that shows the state without
    them.
    """
    if not entry.stale or not show_stale:
        return ""
    changed = [
        f"ID {dependency} ({validities[dependency]})"
        for dependency in sorted(entry.depends_on)
        if validities.get(dependency, "valid") != "valid"
    ]
    if not changed:
        return " [stale]"
    return f" [stale: depends on {', '.join(changed)}]"


def value_text(value: Any) -> str:
    """The text of an entry field value."""
    if isinstance(value, str):
        return value
    return canonical_json(value)


ANNOTATED = RenderFormat(
    goal=_goal_line,
    fact=_fact_line,
    task=_task_line,
)
