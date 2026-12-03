"""The references stage: what an operation must point at.

The checks here resolve the entries an operation names and the version it claims.
They read the state and never write it."""

from __future__ import annotations

from typing import Any

from .kinds import GOAL, TASK, entry_fields
from .models import (
    ADD_ENTRY,
    CONFIRM_ENTRY,
    LINK,
    RETRACT_ENTRY,
    STAGE_PARAMETERS,
    STAGE_REFERENCES,
    UPDATE_ENTRY,
    Entry,
    Event,
    Node,
    Operation,
    Proposal,
    Rejection,
    supersession_chain,
)
from .parameters import check_kind_fields
from .refs import kind_of_params


def check_references(target: Node, operation: Operation, index: int) -> None:
    """The operation refers to entries that exist in the node as it now stands."""
    for field, entry_id in named_entry_ids(target, operation):
        _require_entry(target, entry_id, index, field)
    params = operation.parameters
    if operation.type == UPDATE_ENTRY:
        entry = target.entries[params["id"]]
        merged = {**entry.fields, **params["fields"]}
        check_kind_fields(entry.kind, merged, index, STAGE_PARAMETERS)
    elif operation.type == ADD_ENTRY and params["kind"] == TASK:
        goal = target.entries[params["fields"]["goal_id"]]
        if goal.kind != GOAL:
            raise Rejection(
                STAGE_REFERENCES,
                "not_a_goal",
                f"entry {goal.id} is not a goal",
                op_index=index,
                field="goal_id",
                expected="the id of a goal",
            )

def _require_entry(target: Node, entry_id: int, index: int, field: str = "id") -> Entry:
    entry = target.entries.get(entry_id)
    if entry is None:
        raise Rejection(
            STAGE_REFERENCES,
            "unknown_entry",
            f"entry {entry_id} does not exist",
            op_index=index,
            field=field,
            expected="an existing entry id",
        )
    return entry

def named_entry_ids(target: Node, operation: Operation) -> list[tuple[str, int]]:
    """The entry ids a resolved operation names, with the field that names them."""
    params = operation.parameters
    named: list[tuple[str, int]] = []
    raw_id = params.get("id")
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        named.append(("id", raw_id))
    for dependency in params.get("depends_on") or []:
        if isinstance(dependency, int) and not isinstance(dependency, bool):
            named.append(("depends_on", dependency))
    kind = kind_of_params(params, target)
    fields = params.get("fields")
    if kind is not None and isinstance(fields, dict):
        effective = _effective_fields(target, operation, fields)
        for name in entry_fields(kind):
            value = effective.get(name)
            if isinstance(value, int) and not isinstance(value, bool):
                named.append((name, value))
    return named

def _effective_fields(target: Node, operation: Operation, fields: dict[str, Any]) -> dict[str, Any]:
    """The fields an update leaves behind: the old ones merged with the change."""
    if operation.type != UPDATE_ENTRY:
        return fields
    entry = target.entries.get(operation.parameters["id"])
    if entry is None:
        return fields
    return {**entry.fields, **fields}

def check_base_version(target: Node, proposal: Proposal) -> None:
    """Reject a proposal built against a version whose entries have moved on."""
    base = proposal.base_version
    if base is None:
        return
    if base > target.version:
        raise Rejection(
            STAGE_REFERENCES,
            "base_version_ahead",
            f"base_version {base} is ahead of version {target.version}",
            field="base_version",
            expected=f"a version up to {target.version}",
        )
    touched = touched_entry_ids(target, proposal)
    if not touched:
        return
    if _changed_ids(target, base) & touched:
        raise Rejection(
            STAGE_REFERENCES,
            "base_version_stale",
            f"entries touched by this proposal changed after version {base}",
            field="base_version",
            expected=f"version {base} to still be current",
        )

def touched_entry_ids(target: Node, proposal: Proposal) -> set[int]:
    """The concrete entries a proposal refers to; an alias names an entry of this proposal.

    A confirm also touches what the confirmed entry depends on: a confirmation is a
    claim about that entry in the light of its dependencies, so a dependency that
    moved on leaves the confirmation out of date.
    """
    touched: set[int] = set()
    for operation in proposal.operations:
        params = operation.parameters
        if operation.type in (UPDATE_ENTRY, RETRACT_ENTRY, LINK, CONFIRM_ENTRY):
            touched.update(_as_ids([params.get("id")]))
        elif operation.type == ADD_ENTRY:
            touched.update(_as_ids(params.get("depends_on", [])))
            if params["kind"] == TASK:
                touched.update(_as_ids([params["fields"].get("goal_id")]))
        if operation.type == CONFIRM_ENTRY:
            touched.update(_dependency_ids(target, params.get("id")))
    return touched

def _dependency_ids(target: Node, raw_id: Any) -> set[int]:
    """The ids the named entry depends on; an alias names an entry of this proposal."""
    if not isinstance(raw_id, int) or isinstance(raw_id, bool):
        return set()
    entry = target.entries.get(raw_id)
    if entry is None:
        return set()
    return set(entry.depends_on)

def _changed_ids(target: Node, base: int) -> set[int]:
    """The entries the events after the base version touched, with their versions.

    A change to one version of an entry is a change to the entry, so the versions
    of an entry count with it.
    """
    changed: set[int] = set()
    for event in target.events:
        if event.version_id <= base:
            continue
        for entry_id in event_entry_ids(event):
            changed.add(entry_id)
            changed.update(supersession_chain(target, entry_id))
    return changed

def event_entry_ids(event: Event) -> set[int]:
    """The entries an event refers to."""
    params = event.operation.get("parameters", {})
    identifiers: set[int] = set()
    for key in ("id", "new_id"):
        value = params.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            identifiers.add(value)
    for key in ("depends_on", "supersedes"):
        value = params.get(key)
        if isinstance(value, list):
            identifiers.update(
                item for item in value if isinstance(item, int) and not isinstance(item, bool)
            )
    return identifiers

def _as_ids(values: list[Any]) -> set[int]:
    """The integer ids among the values."""
    return {value for value in values if isinstance(value, int) and not isinstance(value, bool)}
