"""Kind registry: the schema for the fields of each kind of entry.

Only facts are versioned: updating a fact creates a new entry that supersedes the
old one. Goals and tasks are updated in place.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

GOAL = "goal"
FACT = "fact"
TASK = "task"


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


KINDS: dict[str, type[KindFields]] = {GOAL: GoalFields, FACT: FactFields, TASK: TaskFields}

VERSIONED_KINDS = frozenset({FACT})


def kind_model(kind: str) -> type[KindFields]:
    """The schema for a kind; raises KeyError when the kind is unknown."""
    return KINDS[kind]


def validate_fields(kind: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Validate entry fields against the kind schema and fill in the defaults."""
    return kind_model(kind).model_validate(fields).model_dump(mode="python")
