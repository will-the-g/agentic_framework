"""Guarantee: the tool a model is offered describes exactly what the kernel accepts.

The schema is generated from the help text, so the two cannot drift apart.

Guarantees guarded here:
- the schema holds one tool, with a flat shape;
- the enum holds every operation the kernel can apply, and no other;
- the required parameters of the text are the ones the kernel enforces;
- the description names the parameters of every operation.
"""

from __future__ import annotations

from statekernel import build_tool_schema, operation_help
from statekernel.help import operation_help_block
from statekernel.ops import HANDLERS
from statekernel.parameters import HARNESS_OPERATIONS, MODEL_OPERATIONS
from statekernel.tool_schema import operation_specs

INTERNAL_OPERATIONS = ("mark_stale",)


def _schema() -> dict:
    return build_tool_schema()


def test_the_schema_holds_one_tool_with_a_flat_shape() -> None:
    schema = _schema()

    assert schema["name"] == "update_state"
    parameters = schema["parameters"]
    assert parameters["type"] == "object"
    assert set(parameters["properties"]) == {"operations", "base_version"}
    assert parameters["required"] == ["operations"]
    item = parameters["properties"]["operations"]["items"]
    assert set(item["properties"]) == {"type", "parameters"}
    assert item["properties"]["parameters"]["type"] == "object"


def _enum() -> list[str]:
    """The operation names the schema offers."""
    items = _schema()["parameters"]["properties"]["operations"]["items"]
    return list(items["properties"]["type"]["enum"])


def test_the_enum_holds_the_operations_a_model_may_propose() -> None:
    applicable = sorted(set(HANDLERS) - set(INTERNAL_OPERATIONS) - set(HARNESS_OPERATIONS))

    assert sorted(_enum()) == applicable
    assert sorted(_enum()) == sorted(MODEL_OPERATIONS)


def test_the_enum_holds_the_operations_the_help_describes() -> None:
    described = [spec.name for spec in operation_specs(operation_help())]

    assert _enum() == described


def test_the_required_parameters_match_what_the_kernel_enforces() -> None:
    from statekernel.parameters import OPERATION_PARAMETERS

    for spec in operation_specs(operation_help()):
        definition = OPERATION_PARAMETERS[spec.name]
        assert set(spec.required) == set(definition.required)
        assert set(spec.optional) == set(definition.optional)


def test_the_description_names_the_parameters_of_every_operation() -> None:
    description = _schema()["description"]

    for spec in operation_specs(operation_help()):
        assert spec.name in description
        for name in spec.required:
            assert name in description


def test_the_help_block_of_one_operation_matches_the_full_text() -> None:
    text = operation_help()

    for spec in operation_specs(text):
        block = operation_help_block(spec.name)
        assert block in text
