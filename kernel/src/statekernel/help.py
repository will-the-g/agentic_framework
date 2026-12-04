"""The text that tells a model what it may propose.

The text is generated from the same definitions the validators use: the operations
and their parameters from `parameters.py`, the kinds and their fields from
`kinds.py`. The prompt and the checks therefore cannot drift apart.
"""

from __future__ import annotations

from types import NoneType, UnionType
from typing import Any, Literal, Protocol, Union, get_args, get_origin

from pydantic.fields import FieldInfo

from .kinds import KINDS
from .models import Node, Proposal, Rejection
from .parameters import MODEL_OPERATIONS, OPERATION_PARAMETERS

ALIAS_FORM = '{"ref": "<alias>"}'
KINDS_HEADING = "KINDS"
ALIAS_NOTE = (
    "An entry id may be given as an integer, or as "
    f'{ALIAS_FORM}, where the alias names an entry an earlier operation of the same '
    "proposal created."
)


class Rule(Protocol):
    """A rule that refuses a proposal."""

    def __call__(self, node: Node, proposal: Proposal) -> Rejection | None: ...


class RuleProfile(Protocol):
    """The part of a profile that the help text needs."""

    @property
    def name(self) -> str: ...

    @property
    def validators(self) -> tuple[Rule, ...]: ...


def operation_help(profile: RuleProfile | None = None) -> str:
    """The allowed operations and the kinds they write, as text.

    The text is the same on every call: the operations and the kinds are listed in
    a fixed order, and the fields of a kind keep the order of its schema.
    """
    lines: list[str] = ["ALLOWED OPERATIONS", ""]
    lines.extend(_operations_text())
    lines.append(ALIAS_NOTE)
    lines.append("")
    lines.append("KINDS")
    lines.append("")
    lines.extend(_kinds_text())
    if profile is not None:
        lines.append("")
        lines.extend(_profile_text(profile))
    return "\n".join(lines).strip()


def kinds_help() -> str:
    """The kinds an entry may have, with their fields, types, enums and defaults."""
    lines = [KINDS_HEADING, ""]
    lines.extend(_kinds_text())
    return "\n".join(lines).strip()


def operation_help_block(operation: str) -> str:
    """The help of one operation: the parameters it takes.

    The block is the same text the full help gives for that operation, so the
    tool that refuses a proposal can show the model what the operation expects.
    """
    required, optional, _owner = OPERATION_PARAMETERS[operation]
    return "\n".join(
        [
            operation,
            f"  required: {_names(required)}",
            f"  optional: {_names(optional)}",
        ]
    )


def _operations_text() -> list[str]:
    """The lines that list the operations a model may propose, with their parameters."""
    lines: list[str] = []
    for operation in sorted(MODEL_OPERATIONS):
        lines.append(operation_help_block(operation))
        lines.append("")
    return lines


def _names(names: frozenset[str]) -> str:
    """The parameter names, in a fixed order, or a note when there are none."""
    if not names:
        return "(none)"
    return ", ".join(sorted(names))


def _kinds_text() -> list[str]:
    """The lines that list the kinds and their fields."""
    lines: list[str] = []
    for kind in sorted(KINDS):
        lines.append(kind)
        for name, field in KINDS[kind].fields_model.model_fields.items():
            lines.append(f"  {_field_text(name, field)}")
        lines.append("")
    return lines


def _field_text(name: str, field: FieldInfo) -> str:
    """The line of one field: its name, its type, and its default."""
    text = f"{name}: {_type_text(field.annotation)}"
    if not field.is_required():
        text += f" = {field.default!r}"
    return text


def _type_text(annotation: Any) -> str:
    """The text of a type, with the values of an enum."""
    if annotation is NoneType:
        return "None"
    origin = get_origin(annotation)
    if origin is Literal:
        return " | ".join(repr(value) for value in get_args(annotation))
    if origin is Union or origin is UnionType:
        return " | ".join(_type_text(argument) for argument in get_args(annotation))
    name = getattr(annotation, "__name__", None)
    return name if isinstance(name, str) else str(annotation)


def _profile_text(profile: RuleProfile) -> list[str]:
    """The lines that name the profile and the rules it adds."""
    lines = ["PROFILE", f"  name: {profile.name}", "  extra rules:"]
    if not profile.validators:
        lines.append("    (none)")
    for validator in profile.validators:
        lines.append(f"    {getattr(validator, '__name__', str(validator))}")
    return lines
