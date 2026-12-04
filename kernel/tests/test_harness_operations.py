"""Guarantee: the operations of the harness are not the model's to use.

Guarantees guarded here:
- the schema offers only the operations a model may propose;
- every operation says who may propose it;
- a model-authored proposal with a harness operation is refused with a clear rule;
- the tool returns readable text for that refusal.
"""

from __future__ import annotations

import pytest

from statekernel import Operation, Proposal, Rejection, Runtime, build_tool_schema
from statekernel.help import operation_help
from statekernel.parameters import (
    HARNESS_OPERATIONS,
    MODEL_OPERATIONS,
    OPERATION_PARAMETERS,
)
from statekernel.tool_schema import operation_specs


def _enum() -> list[str]:
    """The operation names the schema offers."""
    items = build_tool_schema()["parameters"]["properties"]["operations"]["items"]
    return list(items["properties"]["type"]["enum"])


def test_every_operation_says_who_may_propose_it() -> None:
    for name, (_required, _optional, owner) in OPERATION_PARAMETERS.items():
        assert owner in ("model", "harness"), name


def test_the_schema_offers_only_the_operations_a_model_may_propose() -> None:
    assert sorted(_enum()) == sorted(MODEL_OPERATIONS)


def test_no_harness_operation_is_in_the_schema() -> None:
    for operation in HARNESS_OPERATIONS:
        assert operation not in _enum()


def test_the_descriptions_name_only_the_operations_a_model_may_propose() -> None:
    description = build_tool_schema()["description"]

    for operation in HARNESS_OPERATIONS:
        assert f"- {operation}." not in description
    for operation in MODEL_OPERATIONS:
        assert f"- {operation}." in description


def test_the_help_lists_the_operations_a_model_may_propose() -> None:
    text = operation_help()

    for operation in HARNESS_OPERATIONS:
        assert f"\n{operation}\n" not in text
    for operation in MODEL_OPERATIONS:
        assert f"\n{operation}\n" in text


def test_the_parsed_specs_match_the_model_operations() -> None:
    specs = operation_specs(operation_help())

    assert [spec.name for spec in specs] == sorted(MODEL_OPERATIONS)


def test_a_model_proposal_with_a_harness_operation_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="record_tool_result",
                        parameters={
                            "tool_name": "search",
                            "parameters": {},
                            "status": "completed",
                        },
                    )
                ],
            )
        )

    assert error.value.stage == "operation_types"
    assert error.value.rule == "harness_operation"
    assert error.value.op_index == 0
    assert error.value.field == "type"
    assert "harness" in error.value.message


def test_the_harness_may_propose_its_own_operations(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            author="tool",
            operations=[
                Operation(
                    type="record_tool_request",
                    parameters={"tool_name": "search", "parameters": {}},
                )
            ],
        )
    )

    assert runtime.node.events[0].type == "record_tool_request"


def test_the_tool_returns_readable_text_for_a_harness_operation(runtime: Runtime) -> None:
    from statekernel import handle_update_state

    reply = handle_update_state(
        runtime,
        {
            "operations": [
                {
                    "type": "record_tool_request",
                    "parameters": {"tool_name": "search", "parameters": {}},
                }
            ]
        },
        "p1",
    )

    assert reply.ok is False
    assert "harness_operation" in reply.text
    assert "belongs to the harness" in reply.text
    assert "op_index=0" in reply.text
