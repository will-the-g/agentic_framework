"""Pure reads over a node: the prompt view, the prompt text and the version summaries.

Nothing here modifies a node, and nothing here reaches into the runtime.
"""

from __future__ import annotations

from typing import Any

from .kinds import FACT, GOAL, TASK
from .models import (
    Entry,
    EventResult,
    Node,
    PromptView,
    Rejection,
    VersionSummary,
    canonical_json,
)

RECENT_LIMIT = 5


def build_view(node: Node) -> PromptView:
    """Project a node into the sections a prompt needs."""
    return PromptView(
        partition_id=node.partition_id,
        current_version=node.version,
        active_goals=_select(node, GOAL, ("active",)),
        relevant_facts=_select(node, FACT, ()),
        queued_tasks=_select(node, TASK, ("pending", "in_progress")),
        recent_operations=recent_versions(node, RECENT_LIMIT),
    )


def render(view: PromptView) -> str:
    """Render a prompt view as text."""
    lines: list[str] = ["SYSTEM STATE", f"Current Version: {view.current_version}", ""]
    lines.extend(_section("ACTIVE GOALS", [_goal_line(goal) for goal in view.active_goals]))
    lines.extend(_section("RELEVANT FACTS", [_fact_line(fact) for fact in view.relevant_facts]))
    lines.extend(_section("QUEUED TASKS", [_task_line(task) for task in view.queued_tasks]))
    lines.extend(
        _section(
            "RECENT APPLIED OPERATIONS (Summary)",
            [_version_line(summary) for summary in view.recent_operations],
        )
    )
    return "\n".join(lines).strip()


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
    """The entries of one kind that are valid, not stale and in one of the statuses."""
    selected: list[Entry] = []
    for entry_id in sorted(node.entries):
        entry = node.entries[entry_id]
        if entry.kind != kind or entry.validity != "valid" or entry.stale:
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


def _goal_line(entry: Entry) -> str:
    return (
        f"Goal (ID: {entry.id}, Priority: {entry.fields.get('priority', '')}): "
        f"{entry.fields.get('description', '')}"
    )


def _fact_line(entry: Entry) -> str:
    return (
        f"Fact (ID: {entry.id}, source: {entry.fields.get('source', '')}): "
        f"{_value_text(entry.fields.get('value'))}"
    )


def _task_line(entry: Entry) -> str:
    return (
        f"Task (ID: {entry.id}, Goal ID: {entry.fields.get('goal_id', '')}, "
        f"assigned to {entry.fields.get('assigned_to', '')}, "
        f"status: {entry.fields.get('status', '')}): {entry.fields.get('description', '')}"
    )


def _version_line(summary: VersionSummary) -> str:
    return f"- version {summary.version_id} result: {summary.result}"


def _value_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return canonical_json(value)
