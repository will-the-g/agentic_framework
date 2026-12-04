"""Guarantee: the state tool answers a model, and never raises.

Guarantees guarded here:
- a valid proposal is applied and the reply names the ids it allocated;
- a refusal names the rule, the operation, the field and what was expected, and
  gives the help of the operation that failed;
- every stage of the pipeline produces readable text;
- malformed arguments are refused with a message of their own;
- a base version that no longer holds is refused;
- no arguments at all make the tool raise.
"""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import FakeClock, build_seeded_node
from statekernel import (
    STRICT_PROFILE,
    Operation,
    Proposal,
    Runtime,
    handle_update_state,
)


def _runtime(profile: Any = None) -> Runtime:
    """A runtime over the seeded state."""
    return Runtime(build_seeded_node(), clock=FakeClock(), profile=profile)


def _arguments(*operations: dict[str, Any], base_version: int | None = None) -> dict[str, Any]:
    """The arguments of a tool call."""
    arguments: dict[str, Any] = {"operations": list(operations)}
    if base_version is not None:
        arguments["base_version"] = base_version
    return arguments


def _operation(operation_type: str, **parameters: Any) -> dict[str, Any]:
    """One operation of a tool call."""
    return {"type": operation_type, "parameters": parameters}


def _add_goal(description: str = "G", **extra: Any) -> dict[str, Any]:
    """An operation that adds a goal."""
    return _operation(
        "add_entry",
        kind="goal",
        fields={"description": description, "priority": "high"},
        **extra,
    )


def test_a_valid_proposal_is_applied_and_confirmed() -> None:
    runtime = _runtime()

    reply = handle_update_state(runtime, _arguments(_add_goal()), "p1")

    assert reply.ok is True
    assert "version 1" in reply.text
    assert "goal#4" in reply.text
    assert runtime.node.entries[4].fields["description"] == "G"


def test_the_reply_names_the_aliases_it_resolved() -> None:
    runtime = _runtime()

    reply = handle_update_state(
        runtime,
        _arguments(
            _add_goal(ref="goal"),
            _operation(
                "add_entry",
                kind="task",
                fields={"goal_id": {"ref": "goal"}, "description": "T", "assigned_to": "planner"},
            ),
        ),
        "p1",
    )

    assert reply.ok is True
    assert "goal -> 4" in reply.text
    assert "task#5" in reply.text


def test_a_malformed_call_is_refused_with_a_message() -> None:
    runtime = _runtime()

    reply = handle_update_state(runtime, "not an object", "p1")

    assert reply.ok is False
    assert "must be an object" in reply.text
    assert "malformed_tool_arguments" in reply.text


def test_operations_that_are_not_a_list_are_refused() -> None:
    runtime = _runtime()

    reply = handle_update_state(runtime, {"operations": {"type": "add_entry"}}, "p1")

    assert reply.ok is False
    assert "operations must be a list" in reply.text


def test_an_operation_without_its_parameters_is_refused() -> None:
    runtime = _runtime()

    reply = handle_update_state(runtime, {"operations": [{"type": "add_entry"}]}, "p1")

    assert reply.ok is False
    assert "needs its parameters" in reply.text


def test_a_base_version_that_is_not_a_whole_number_is_refused() -> None:
    runtime = _runtime()

    reply = handle_update_state(runtime, _arguments(_add_goal(), base_version="one"), "p1")

    assert reply.ok is False
    assert "base_version must be an integer" in reply.text


def test_an_unknown_operation_is_refused_with_its_help() -> None:
    runtime = _runtime()

    reply = handle_update_state(runtime, _arguments(_operation("fly", id=1)), "p1")

    assert reply.ok is False
    assert "unknown_operation_type" in reply.text
    assert "op_index=0" in reply.text
    assert "unsupported operation type: fly" in reply.text


def test_a_missing_parameter_is_refused_with_its_help() -> None:
    runtime = _runtime()

    reply = handle_update_state(runtime, _arguments(_operation("add_entry", kind="goal")), "p1")

    assert reply.ok is False
    assert "missing_parameter" in reply.text
    assert "field=fields" in reply.text
    assert "Help for add_entry" in reply.text


def test_an_unknown_entry_is_refused() -> None:
    runtime = _runtime()

    reply = handle_update_state(
        runtime,
        _arguments(_operation("update_entry", id=404, fields={"value": "x"})),
        "p1",
    )

    assert reply.ok is False
    assert "unknown_entry" in reply.text
    assert "op_index=0" in reply.text
    assert "field=id" in reply.text


def test_a_semantic_refusal_is_refused() -> None:
    runtime = _runtime()

    reply = handle_update_state(
        runtime, _arguments(_operation("confirm_entry", id=3)), "p1"
    )

    assert reply.ok is False
    assert "not_stale" in reply.text
    assert "stage=semantics" in reply.text


def test_a_policy_refusal_is_refused() -> None:
    runtime = _runtime(STRICT_PROFILE)

    reply = handle_update_state(
        runtime,
        _arguments(
            _operation(
                "add_entry",
                kind="fact",
                fields={"type": "t", "value": "v", "source": "tool"},
            )
        ),
        "p1",
    )

    assert reply.ok is False
    assert "tool_source_unrecorded" in reply.text
    assert "field=tool_event" in reply.text


def test_a_base_version_that_no_longer_holds_is_refused() -> None:
    runtime = _runtime()
    runtime.apply_proposal(
        Proposal(
            proposal_id="p0",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "a newer value"}}
                )
            ],
        )
    )

    reply = handle_update_state(
        runtime,
        _arguments(
            _operation("update_entry", id=4, fields={"value": "newer still"}),
            base_version=0,
        ),
        "p1",
    )

    assert reply.ok is False
    assert "base_version_stale" in reply.text


def test_a_refused_proposal_changes_nothing() -> None:
    runtime = _runtime()
    before = runtime.node.model_dump(mode="json")

    reply = handle_update_state(
        runtime,
        _arguments(_operation("update_entry", id=404, fields={"value": "x"})),
        "p1",
    )

    assert reply.ok is False
    assert runtime.node.model_dump(mode="json") == before


VALUES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.text(),
    st.lists(st.text(), max_size=3),
    st.dictionaries(st.text(), st.integers(), max_size=3),
)


@settings(max_examples=200, deadline=None)
@given(arguments=VALUES)
def test_the_tool_never_raises_on_any_arguments(arguments: Any) -> None:
    runtime = _runtime()

    reply = handle_update_state(runtime, arguments, "p1")

    assert isinstance(reply.ok, bool)
    assert isinstance(reply.text, str)
    assert reply.text


@settings(max_examples=200, deadline=None)
@given(
    kind=st.text(),
    parameters=st.dictionaries(st.text(), VALUES, max_size=3),
    base_version=st.one_of(st.none(), st.integers()),
)
def test_the_tool_never_raises_on_any_operation(
    kind: str, parameters: dict[str, Any], base_version: int | None
) -> None:
    runtime = _runtime()
    arguments = _arguments(_operation(kind, **parameters), base_version=base_version)

    reply = handle_update_state(runtime, arguments, "p1")

    assert isinstance(reply.ok, bool)
    assert reply.text
