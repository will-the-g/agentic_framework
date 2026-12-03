"""Guarantee: a malformed stored event is refused on replay instead of being applied."""

from __future__ import annotations

from typing import Any

import pytest

from conftest import build_seeded_node
from statekernel import Event, Node, Rejection, replay


def _broken(**overrides: Any) -> Event:
    """A malformed event, with the given fields replaced."""
    fields: dict[str, Any] = {
        "event_id": "broken",
        "version_id": 1,
        "type": "add_entry",
        "author": "model",
        "operation": {"type": "add_entry", "parameters": {}},
        "result": "success",
        "timestamp": "2026-01-01T00:00:00",
        "proposal_id": "p2",
    }
    fields.update(overrides)
    return Event.model_construct(**fields)


def _node_with(event: Event) -> Node:
    """A node whose log holds one malformed event."""
    node = build_seeded_node()
    node.events.append(event)
    return node


def test_an_event_with_a_bad_field_is_rejected() -> None:
    node = _node_with(_broken(version_id="not-an-integer"))

    with pytest.raises(Rejection) as error:
        replay(node, node.version)

    assert error.value.rule == "malformed_event"


def test_an_event_without_a_concrete_operation_is_rejected() -> None:
    node = _node_with(_broken(operation={}))

    with pytest.raises(Rejection) as error:
        replay(node, node.version)

    assert error.value.rule == "malformed_event"


def test_an_event_that_contradicts_its_operation_is_rejected() -> None:
    node = _node_with(_broken(type="goal_update"))

    with pytest.raises(Rejection) as error:
        replay(node, node.version)

    assert error.value.rule == "malformed_event"
