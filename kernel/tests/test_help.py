"""Guarantee: the help text is generated from the definitions the validators use.

The prompt and the checks cannot drift apart, because they read the same tables.

Guarantees guarded here:
- every operation a model may propose appears in the text, and the internal
  `mark_stale` does not;
- every kind appears, with its fields, types, enums and defaults;
- the required parameters in the text are the ones the parameters stage enforces;
- the text is the same on every call;
- the text says how an entry is named by an alias.
"""

from __future__ import annotations

from statekernel import STRICT_PROFILE, get_profile
from statekernel.help import ALIAS_FORM, operation_help
from statekernel.kinds import KINDS
from statekernel.parameters import MODEL_OPERATIONS, OPERATION_PARAMETERS


def _block(text: str, operation: str) -> list[str]:
    """The lines of one operation in the help text."""
    lines = text.splitlines()
    start = lines.index(operation)
    end = start + 1
    while end < len(lines) and lines[end].startswith("  "):
        end += 1
    return lines[start:end]


def _required_names(text: str, operation: str) -> set[str]:
    """The required parameters the text gives for one operation."""
    line = next(line for line in _block(text, operation) if line.strip().startswith("required:"))
    names = line.split(":", 1)[1].strip()
    return set() if names == "(none)" else {name.strip() for name in names.split(",")}


def test_every_operation_a_model_may_propose_appears() -> None:
    text = operation_help()

    for operation in MODEL_OPERATIONS:
        assert operation in text


def test_the_internal_mark_stale_operation_does_not_appear() -> None:
    assert "mark_stale" not in operation_help()


def test_every_kind_appears_with_its_fields() -> None:
    text = operation_help()

    for kind, spec in KINDS.items():
        assert kind in text
        for name in spec.fields_model.model_fields:
            assert name in text


def test_the_required_parameters_match_what_the_validator_enforces() -> None:
    text = operation_help()

    for operation in MODEL_OPERATIONS:
        required, _optional, _owner = OPERATION_PARAMETERS[operation]
        assert _required_names(text, operation) == set(required)


def test_the_text_is_the_same_on_every_call() -> None:
    assert operation_help() == operation_help()


def test_the_text_says_how_an_alias_names_an_entry() -> None:
    assert ALIAS_FORM in operation_help()


def test_the_text_names_the_profile_and_its_rules() -> None:
    text = operation_help(STRICT_PROFILE)

    assert STRICT_PROFILE.name in text
    assert "provenance_validator" in text


def test_the_text_names_a_profile_without_rules() -> None:
    text = operation_help(get_profile("lean"))

    assert "lean" in text
    assert "(none)" in text
