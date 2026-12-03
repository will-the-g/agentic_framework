"""Guarantee: the models refuse unknown fields and wrong types at runtime."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from statekernel import (
    Entry,
    Event,
    Node,
    Operation,
    PolicyDecision,
    PromptView,
    Proposal,
    VersionSummary,
)

UNKNOWN_FIELD_CASES = [
    pytest.param(
        Entry,
        {"id": 1, "kind": "goal", "fields": {}, "author": "model", "created_event": "e"},
        id="entry",
    ),
    pytest.param(
        Event,
        {
            "event_id": "e",
            "version_id": 1,
            "type": "add_entry",
            "author": "model",
            "operation": {},
            "result": "success",
            "timestamp": "t",
            "proposal_id": "p",
        },
        id="event",
    ),
    pytest.param(Node, {"partition_id": "root"}, id="node"),
    pytest.param(Operation, {"type": "add_entry", "parameters": {}}, id="operation"),
    pytest.param(
        Proposal,
        {"proposal_id": "p", "operations": [{"type": "add_entry", "parameters": {}}]},
        id="proposal",
    ),
    pytest.param(PolicyDecision, {"decision": "allow"}, id="policy_decision"),
    pytest.param(VersionSummary, {"version_id": 1, "result": "success"}, id="version_summary"),
    pytest.param(
        PromptView,
        {
            "partition_id": "root",
            "current_version": 0,
            "active_goals": [],
            "relevant_facts": [],
            "queued_tasks": [],
            "recent_operations": [],
        },
        id="prompt_view",
    ),
]


@pytest.mark.parametrize(("model", "kwargs"), UNKNOWN_FIELD_CASES)
def test_unknown_fields_are_rejected(model, kwargs) -> None:
    with pytest.raises(ValidationError):
        model(**kwargs, unexpected="surprise")


WRONG_TYPE_CASES = [
    pytest.param(Node, {"partition_id": 7}, id="partition_id"),
    pytest.param(
        Entry,
        {"id": "1", "kind": "goal", "fields": {}, "author": "model", "created_event": "e"},
        id="entry_id",
    ),
    pytest.param(Operation, {"type": "add_entry", "parameters": []}, id="parameters"),
    pytest.param(Proposal, {"proposal_id": "p", "operations": []}, id="empty_operations"),
    pytest.param(
        Proposal,
        {"proposal_id": "p", "operations": [{"type": 1, "parameters": {}}]},
        id="operation_type",
    ),
    pytest.param(PolicyDecision, {"decision": "maybe"}, id="decision"),
    pytest.param(
        Entry,
        {"id": 1, "kind": "goal", "fields": {}, "author": "robot", "created_event": "e"},
        id="author",
    ),
]


@pytest.mark.parametrize(("model", "kwargs"), WRONG_TYPE_CASES)
def test_wrong_types_are_rejected(model, kwargs) -> None:
    with pytest.raises(ValidationError):
        model(**kwargs)


def test_a_child_is_not_an_author() -> None:
    """A sub-agent is a tool call now, so nothing is authored by a child."""
    with pytest.raises(ValidationError):
        Entry(id=1, kind="goal", fields={}, author="child", created_event="e")
