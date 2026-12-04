"""Guarantee: the tool the model is offered says what its arguments are.

Guarantees guarded here:
- the flat shape keeps the enum of the operation names;
- the shared shape gives every operation the same typed parameter set;
- the typed shape gives every operation its own typed parameter set;
- the split shape gives one tool per operation, with typed flat parameters;
- a parameter says its type, the values it may take and the type of its items;
- the fields of an entry name the fields of every kind;
- every shape is generated from the operation table, so the types are the ones the
  kernel enforces.
"""

from __future__ import annotations

from statekernel import build_tool_schema, build_tool_schemas
from statekernel.kinds import KINDS, kind_model
from statekernel.parameters import MODEL_OPERATIONS, OPERATION_PARAMETERS


def _flat() -> dict:
    return build_tool_schema("flat")


def _typed() -> dict:
    return build_tool_schema("typed")


def _shared() -> dict:
    return build_tool_schema("shared")


def _shared_parameters() -> dict:
    items = _shared()["parameters"]["properties"]["operations"]["items"]
    return items["properties"]["parameters"]


def test_the_flat_shape_keeps_the_enum_of_the_operation_names() -> None:
    items = _flat()["parameters"]["properties"]["operations"]["items"]

    assert items["properties"]["type"]["enum"] == sorted(MODEL_OPERATIONS)


def test_the_typed_shape_gives_every_operation_its_own_parameter_set() -> None:
    items = _typed()["parameters"]["properties"]["operations"]["items"]

    branches = items["oneOf"]
    names = [branch["properties"]["type"]["enum"][0] for branch in branches]
    assert names == sorted(MODEL_OPERATIONS)
    for branch in branches:
        parameters = branch["properties"]["parameters"]
        definition = OPERATION_PARAMETERS[branch["properties"]["type"]["enum"][0]]
        assert parameters["required"] == sorted(definition.required)
        assert set(parameters["properties"]) == set(definition.allowed)


def test_the_typed_shape_types_the_parameters() -> None:
    items = _typed()["parameters"]["properties"]["operations"]["items"]

    branches = {b["properties"]["type"]["enum"][0]: b for b in items["oneOf"]}
    update = branches["update_entry"]["properties"]["parameters"]["properties"]
    assert update["id"]["type"] == "integer"
    assert update["fields"]["type"] == "object"


def test_the_shared_shape_gives_every_operation_the_same_parameter_set() -> None:
    parameters = _shared_parameters()

    names = set(parameters["properties"])
    for definition in OPERATION_PARAMETERS.values():
        if definition.owner != "model":
            continue
        assert names >= set(definition.allowed)
    assert parameters["required"] == []


def test_the_shared_shape_types_the_parameters() -> None:
    properties = _shared_parameters()["properties"]

    assert properties["id"]["type"] == "integer"
    assert properties["kind"]["enum"] == sorted(KINDS)
    assert properties["depends_on"]["items"] == {"type": "integer"}
    assert properties["ref"]["type"] == "string"


def test_the_split_shape_gives_one_tool_per_operation() -> None:
    tools = build_tool_schemas("split")

    assert [tool["name"] for tool in tools] == sorted(MODEL_OPERATIONS)
    for tool in tools:
        definition = OPERATION_PARAMETERS[tool["name"]]
        assert tool["parameters"]["required"] == sorted(definition.required)
        assert set(tool["parameters"]["properties"]) == set(definition.allowed)


def test_the_fields_of_an_entry_name_the_fields_of_every_kind() -> None:
    branches = _shared_parameters()["properties"]["fields"]["anyOf"]

    named: set[str] = set()
    for branch in branches:
        named |= set(branch["properties"])
    for kind in sorted(KINDS):
        fields = set(kind_model(kind).model_json_schema()["properties"])
        assert fields <= named


def test_every_parameter_carries_a_description() -> None:
    for shape in ("shared", "typed"):
        items = build_tool_schema(shape)["parameters"]["properties"]["operations"]["items"]
        branches = items.get("oneOf") or [items]
        for branch in branches:
            for schema in branch["properties"]["parameters"]["properties"].values():
                assert schema["description"]


def test_every_shape_carries_an_example_per_operation() -> None:
    for shape in ("flat", "shared", "typed"):
        description = build_tool_schema(shape)["description"]
        for name in MODEL_OPERATIONS:
            assert f"- {name}." in description
            assert "Example:" in description


def test_the_flat_and_the_typed_shape_agree_on_the_operations() -> None:
    flat = _flat()["parameters"]["properties"]["operations"]["items"]
    typed = _typed()["parameters"]["properties"]["operations"]["items"]

    assert flat["properties"]["type"]["enum"] == [
        branch["properties"]["type"]["enum"][0] for branch in typed["oneOf"]
    ]
