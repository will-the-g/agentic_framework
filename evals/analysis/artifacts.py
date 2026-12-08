"""Offline: the templates whose question does not determine the answer.

A question has to name the facts its answer is built from, and the count of the
answer has to be a number the model can find. This finds the templates where one
of those two does not hold, so that a failure on them is the task's doing and
not the model's.

The checks are:

- the amount the chain multiplies by a count is named after the whole item, so
  a reader can take it for the price of the item and leave the count out;
- the question names a fact the chain never reads;
- the world holds a number that contradicts the count the answer wants, under
  the same name the answer uses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from generator.grammar import Spec
from generator.instances import generate
from generator.library import TemplateDef, library

# The words of a label that name a whole item rather than a part of one.
WHOLE_ITEM = ("of leg", "of dish", "of load", "of tray", "of ticket")
UNIT_ITEM = ("of cell", "of an item", "per ")
NUMBERS = re.compile(r"\d+")


@dataclass(frozen=True)
class Finding:
    """One thing about a template that its question does not settle."""

    template: str
    kind: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        """The finding as plain data."""
        return {"template": self.template, "kind": self.kind, "detail": self.detail}


def findings(template: str, kind: str = "A", seed: int = 1) -> list[Finding]:
    """What the question of a template does not settle."""
    definition = library()[template]
    instance = generate(template, kind, seed)
    spec = instance.spec
    found: list[Finding] = []
    found.extend(_the_amount_is_whole(template, definition, spec))
    found.extend(_the_question_names_more(template, spec))
    found.extend(_the_world_contradicts_the_count(template, spec))
    return found


def _the_amount_is_whole(
    template: str, definition: TemplateDef, spec: Spec
) -> list[Finding]:
    """The amount the chain multiplies is named after the whole item."""
    if not _multiplies_a_count(spec):
        return []
    for group in definition.facts:
        if group.role != "amount" or not group.per_item:
            continue
        for fact in spec.facts:
            if not fact.name.startswith(group.name.split("{")[0]):
                continue
            label = fact.label.lower()
            if any(mark in label for mark in WHOLE_ITEM) and not any(
                mark in label for mark in UNIT_ITEM
            ):
                return [
                    Finding(
                        template,
                        "the amount is named after the whole item",
                        f"{fact.name} is {fact.label!r} and the answer multiplies it by a count",
                    )
                ]
    return []


def _multiplies_a_count(spec: Spec) -> bool:
    """True when the chain multiplies the amount of the task by a count."""
    for step in spec.chain:
        if step.kind == "product" and len(step.inputs) == 2:
            return True
    return False


def _the_question_names_more(template: str, spec: Spec) -> list[Finding]:
    """The question names a fact the answer never reads."""
    used = {fact for step in spec.chain for fact in step.inputs}
    named = []
    for fact in spec.facts:
        if fact.name.startswith("note_") or fact.name in used:
            continue
        if fact.label.split()[0].lower() in spec.question.lower():
            named.append(fact)
    if not named:
        return []
    return [
        Finding(
            template,
            "the question names a fact the answer ignores",
            ", ".join(f"{fact.name} ({fact.label})" for fact in named),
        )
    ]


def _the_world_contradicts_the_count(template: str, spec: Spec) -> list[Finding]:
    """The world holds a number that contradicts the count the answer wants."""
    wanted = float(spec.extra.get("count", 0.0))
    if wanted <= 0:
        return []
    for fact in spec.facts:
        if fact.name.startswith("note_"):
            continue
        if float(fact.value) == wanted:
            continue
        if fact.name != "count":
            continue
        return [
            Finding(
                template,
                "the world holds a count the answer does not want",
                f"the world holds {fact.name}={fact.value:.0f} ({fact.label}) "
                f"and the answer wants {wanted:.0f}",
            )
        ]
    return []


def all_findings(kinds: tuple[str, ...] = ("A",)) -> list[Finding]:
    """The findings of every template of the library."""
    found: list[Finding] = []
    for template in library():
        for kind in kinds:
            found.extend(findings(template, kind))
    return found


def by_template(found: list[Finding]) -> dict[str, list[Finding]]:
    """The findings, grouped by the template they are about."""
    grouped: dict[str, list[Finding]] = {}
    for finding in found:
        grouped.setdefault(finding.template, []).append(finding)
    return grouped


def report() -> str:
    """The findings of the library, as a table."""
    lines = [
        "| template | what the question does not settle | detail |",
        "|---|---|---|",
    ]
    for template, own in sorted(by_template(all_findings()).items()):
        for finding in own:
            lines.append(f"| {template} | {finding.kind} | {finding.detail} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Print the findings of the library."""
    print(report())


if __name__ == "__main__":
    main()
