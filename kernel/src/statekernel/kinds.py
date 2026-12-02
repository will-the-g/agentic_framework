"""Kind registry: the schema for the fields of each kind of entry.

Only facts are versioned: updating a fact creates a new entry that supersedes the
old one. Goals and tasks are updated in place. A kind also declares which of its
fields name other entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

GOAL = "goal"
FACT = "fact"
TASK = "task"
DELEGATION = "delegation"
RESULT = "result"


class KindFields(BaseModel):
    """Base for kind schemas: unknown fields are rejected, types are exact."""

    model_config = ConfigDict(extra="forbid", strict=True)


class GoalFields(KindFields):
    """A goal that work is organised around."""

    description: str
    status: Literal["active", "completed", "abandoned"] = "active"
    priority: str


class FactFields(KindFields):
    """A fact: a piece of information with a source."""

    type: str
    value: Any
    source: Literal["user", "tool", "model", "system"]


class TaskFields(KindFields):
    """A unit of work belonging to a goal."""

    goal_id: int
    description: str
    status: Literal["pending", "in_progress", "done", "failed"] = "pending"
    assigned_to: str


class DelegationFields(KindFields):
    """A delegation of work to a child partition."""

    child_id: str
    brief: str
    status: Literal["pending", "completed", "failed", "timed_out", "cancelled"] = "pending"
    group: str | None = None
    result_id: int | None = None


class ResultFields(KindFields):
    """A result package a child delivered to its parent."""

    child_id: str
    delegation_id: int
    status: Literal["completed", "failed", "partial"]
    summary: str
    items: list[dict[str, Any]] = Field(default_factory=list)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    adopted: list[int] = Field(default_factory=list)


@dataclass(frozen=True)
class KindSpec:
    """A kind of entry: its field schema, the fields that name entries, who may write it."""

    fields_model: type[KindFields]
    entry_fields: tuple[str, ...] = ()
    framework_only: bool = False


KINDS: dict[str, KindSpec] = {
    GOAL: KindSpec(GoalFields),
    FACT: KindSpec(FactFields),
    TASK: KindSpec(TaskFields, ("goal_id",)),
    DELEGATION: KindSpec(DelegationFields, framework_only=True),
    RESULT: KindSpec(ResultFields, framework_only=True),
}

VERSIONED_KINDS = frozenset({FACT})

FRAMEWORK_KINDS = frozenset(kind for kind, spec in KINDS.items() if spec.framework_only)


def kind_model(kind: str) -> type[KindFields]:
    """The schema for a kind; raises KeyError when the kind is unknown."""
    return KINDS[kind].fields_model


def entry_fields(kind: str) -> tuple[str, ...]:
    """The fields of a kind whose values name other entries."""
    return KINDS[kind].entry_fields


def is_framework_kind(kind: str) -> bool:
    """True when only the framework may write entries of this kind."""
    return kind in FRAMEWORK_KINDS


def validate_fields(kind: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Validate entry fields against the kind schema and fill in the defaults."""
    return kind_model(kind).model_validate(fields).model_dump(mode="python")
