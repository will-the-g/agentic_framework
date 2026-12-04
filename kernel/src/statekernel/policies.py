"""Swappable policies, and the named profiles that group them.

A policy moves one named axis of behaviour. A profile is a named set of policy
choices. The kernel does not depend on any of it: the log, the versions, the ids,
the hashes, the atomic apply and the replay are the same under every profile.

The axes moved here are the size of the text a model reads (render), the size of the
text a model is told when it is wrong (feedback), and extra rules a host wants to
enforce in the policy stage (validators).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from .kinds import FACT
from .models import (
    ADD_ENTRY,
    RECORD_TOOL_RESULT,
    STAGE_POLICY,
    UPDATE_ENTRY,
    Entry,
    Node,
    Operation,
    PromptView,
    Proposal,
    Rejection,
)
from .render import RenderFormat, build_view, render_view, stale_marker, value_text


class RenderPolicy(Protocol):
    """Renders a node as the text a model reads."""

    def __call__(self, node: Node) -> str: ...


class FeedbackPolicy(Protocol):
    """Turns a rejection into the text a model is told when it is wrong."""

    def __call__(self, rejection: Rejection) -> str: ...


Validator = Callable[[Node, Proposal], Rejection | None]


@dataclass(frozen=True)
class Profile:
    """A named set of policy choices."""

    name: str
    render: RenderPolicy
    feedback: FeedbackPolicy
    validators: tuple[Validator, ...] = ()


def annotated_render(node: Node) -> str:
    """The default rendering: full headers and the stale marker."""
    from .render import render

    return render(build_view(node))


def compact_render(node: Node) -> str:
    """A shorter rendering that keeps the same information."""
    return render_view(build_view(node), COMPACT)


def _compact_goal(entry: Entry, view: PromptView) -> str:
    return (
        f"Goal#{entry.id} {entry.fields.get('priority', '')}: "
        f"{entry.fields.get('description', '')}"
        f"{stale_marker(entry, view.entry_validities, view.show_stale)}"
    )


def _compact_fact(entry: Entry, view: PromptView) -> str:
    return (
        f"Fact#{entry.id} {entry.fields.get('source', '')}: "
        f"{value_text(entry.fields.get('value'))}"
        f"{stale_marker(entry, view.entry_validities, view.show_stale)}"
    )


def _compact_task(entry: Entry, view: PromptView) -> str:
    return (
        f"Task#{entry.id} goal#{entry.fields.get('goal_id', '')} "
        f"{entry.fields.get('assigned_to', '')} {entry.fields.get('status', '')}: "
        f"{entry.fields.get('description', '')}"
        f"{stale_marker(entry, view.entry_validities, view.show_stale)}"
    )


COMPACT = RenderFormat(
    goal=_compact_goal,
    fact=_compact_fact,
    task=_compact_task,
)


def detailed_feedback(rejection: Rejection) -> str:
    """The full message, with the value that was expected."""
    return f"{rejection.message} (expected: {rejection.expected})"


def terse_feedback(rejection: Rejection) -> str:
    """The rule, the operation and the field, and nothing else."""
    return f"{rejection.rule} op={rejection.op_index} field={rejection.field}"


def provenance_validator(node: Node, proposal: Proposal) -> Rejection | None:
    """A fact that claims a tool source must name a recorded tool result.

    The kernel does not judge whether the fact is true. It checks where the fact
    came from, so that a claim of a tool source points at a tool result the log
    holds. The facts of other sources are left alone.
    """
    for index, operation in enumerate(proposal.operations):
        fields = _fact_fields(node, operation)
        if fields is None or fields.get("source") != "tool":
            continue
        tool_event = fields.get("tool_event")
        if isinstance(tool_event, str) and _is_tool_result(node, tool_event):
            continue
        raise Rejection(
            STAGE_POLICY,
            "tool_source_unrecorded",
            _provenance_message(tool_event),
            op_index=index,
            field="tool_event",
            expected="the event id of a recorded tool result",
        )
    return None


def _fact_fields(node: Node, operation: Operation) -> dict[str, Any] | None:
    """The fields of the fact an operation writes, or None when it writes no fact."""
    params = operation.parameters
    if operation.type == ADD_ENTRY:
        if params.get("kind") != FACT:
            return None
        fields = params.get("fields")
        return fields if isinstance(fields, dict) else None
    if operation.type != UPDATE_ENTRY:
        return None
    fields = params.get("fields")
    if not isinstance(fields, dict):
        return None
    entry = _updated_entry(node, params.get("id"))
    if entry is None:
        return fields
    return {**entry.fields, **fields}


def _updated_entry(node: Node, raw_id: Any) -> Entry | None:
    """The entry an update writes over; an alias names an entry of this proposal."""
    if not isinstance(raw_id, int) or isinstance(raw_id, bool):
        return None
    return node.entries.get(raw_id)


def _is_tool_result(node: Node, event_id: str) -> bool:
    """True when the node's log holds a tool result with that event id."""
    return any(
        event.event_id == event_id and event.type == RECORD_TOOL_RESULT for event in node.events
    )


def _provenance_message(tool_event: Any) -> str:
    """Why the fact cannot claim a tool source."""
    if not isinstance(tool_event, str):
        return "a fact with source 'tool' must name the tool result it came from"
    return f"{tool_event!r} is not a recorded tool result"


DEFAULT_PROFILE = Profile("default", annotated_render, detailed_feedback, ())
LEAN_PROFILE = Profile("lean", compact_render, terse_feedback, ())
STRICT_PROFILE = Profile("strict", annotated_render, detailed_feedback, (provenance_validator,))

PROFILES: dict[str, Profile] = {
    DEFAULT_PROFILE.name: DEFAULT_PROFILE,
    LEAN_PROFILE.name: LEAN_PROFILE,
    STRICT_PROFILE.name: STRICT_PROFILE,
}


def get_profile(name: str) -> Profile:
    """The named profile; raises KeyError when there is no such profile."""
    return PROFILES[name]
