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
from typing import Protocol

from .models import Entry, Node, Proposal, Rejection
from .render import RenderFormat, build_view, render_view, stale_marker, value_text


class RenderPolicy(Protocol):
    """Renders a node as the text a model reads."""

    def __call__(self, node: Node, delegation: Entry | None = None) -> str: ...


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


def annotated_render(node: Node, delegation: Entry | None = None) -> str:
    """The default rendering: full headers and the stale marker."""
    from .render import render

    return render(build_view(node, delegation))


def compact_render(node: Node, delegation: Entry | None = None) -> str:
    """A shorter rendering that keeps the same information, but drops the seed marker."""
    return render_view(build_view(node, delegation), COMPACT)


def _compact_delegation_header(delegation: Entry) -> str:
    """The header a child sees: the status of its delegation."""
    return f"[delegation {delegation.fields.get('status', '')}]"


def _compact_goal(entry: Entry, validities: dict[int, str]) -> str:
    return (
        f"Goal#{entry.id} {entry.fields.get('priority', '')}: "
        f"{entry.fields.get('description', '')}{stale_marker(entry, validities)}"
    )


def _compact_fact(entry: Entry, validities: dict[int, str]) -> str:
    return (
        f"Fact#{entry.id} {entry.fields.get('source', '')}: "
        f"{value_text(entry.fields.get('value'))}{stale_marker(entry, validities)}"
    )


def _compact_task(entry: Entry, validities: dict[int, str]) -> str:
    return (
        f"Task#{entry.id} goal#{entry.fields.get('goal_id', '')} "
        f"{entry.fields.get('assigned_to', '')} {entry.fields.get('status', '')}: "
        f"{entry.fields.get('description', '')}{stale_marker(entry, validities)}"
    )


def _compact_delegation(entry: Entry, validities: dict[int, str]) -> str:
    return (
        f"Delegation#{entry.id} {entry.fields.get('child_id', '')} "
        f"{entry.fields.get('status', '')}: {entry.fields.get('brief', '')}"
        f"{stale_marker(entry, validities)}"
    )


def _compact_result(entry: Entry, validities: dict[int, str]) -> str:
    items = entry.fields.get("items", [])
    conflicts = entry.fields.get("conflicts", [])
    return (
        f"Result#{entry.id} {entry.fields.get('child_id', '')} {entry.fields.get('status', '')} "
        f"{len(items)} items {len(conflicts)} conflicts: {entry.fields.get('summary', '')}"
        f"{stale_marker(entry, validities)}"
    )


COMPACT = RenderFormat(
    goal=_compact_goal,
    fact=_compact_fact,
    task=_compact_task,
    delegation=_compact_delegation,
    result=_compact_result,
    delegation_header=_compact_delegation_header,
    mark_seeds=False,
)


def detailed_feedback(rejection: Rejection) -> str:
    """The full message, with the value that was expected."""
    return f"{rejection.message} (expected: {rejection.expected})"


def terse_feedback(rejection: Rejection) -> str:
    """The rule, the operation and the field, and nothing else."""
    return f"{rejection.rule} op={rejection.op_index} field={rejection.field}"


DEFAULT_PROFILE = Profile("default", annotated_render, detailed_feedback, ())
LEAN_PROFILE = Profile("lean", compact_render, terse_feedback, ())

PROFILES: dict[str, Profile] = {
    DEFAULT_PROFILE.name: DEFAULT_PROFILE,
    LEAN_PROFILE.name: LEAN_PROFILE,
}


def get_profile(name: str) -> Profile:
    """The named profile; raises KeyError when there is no such profile."""
    return PROFILES[name]
