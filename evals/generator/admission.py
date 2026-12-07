"""The admission battery: the checks a template passes before it joins the library.

A template is data, so nothing stops a bad record from joining the library. The
battery is what says a template is a task: it is well formed, it discriminates
between the world before the change and the world after it, it is reproducible,
and the model can act on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from generator.grammar import (
    KIND_IRRELEVANT,
    KIND_NONE,
    KINDS,
    Spec,
)
from generator.instances import Instance, generate
from generator.library import library, place_tool, read_tool, splits

SEEDS = (1, 2)


@dataclass(frozen=True)
class Check:
    """One check of the battery, and what it found."""

    name: str
    passed: bool
    detail: str


def admit(template: str, kind: str, seed: int) -> list[Check]:
    """The checks of one task of the library."""
    instance = generate(template, kind, seed)
    return admit_instance(
        instance,
        lambda: generate(template, kind, seed),
        read_tool(template)[0],
        place_tool(template)[0],
    )


def admit_instance(
    instance: Instance, rebuild: Any, read_name: str = "", place_name: str = ""
) -> list[Check]:
    """The checks of one task, whatever path built it.

    The sealed sets are tasks of the same kind, and the battery checks them the
    same way: the only thing they may not do is let a model near them.
    """
    spec = instance.spec
    return [
        _deterministic(instance, rebuild),
        _the_chain_closes(spec),
        _the_answer_holds_two_fields(instance),
        _the_facts_have_distinct_names(spec),
        _the_question_names_the_item_to_place(spec),
        _the_world_has_its_tools(read_name, place_name),
        _the_change_moves_the_answer(instance, kind_of(instance)),
        _the_irrelevant_change_moves_nothing(instance, kind_of(instance)),
        _there_is_no_change_without_a_change(instance, kind_of(instance)),
        _the_change_is_where_it_belongs(spec, kind_of(instance)),
    ]


def kind_of(instance: Instance) -> str:
    """The kind of a task."""
    return instance.spec.kind


def failures(template: str, kind: str, seed: int) -> list[str]:
    """The checks one task of the library does not pass."""
    return [check.name for check in admit(template, kind, seed) if not check.passed]


def admitted(template: str, kind: str, seed: int = 1) -> bool:
    """True when a task of the library passes every check."""
    return not failures(template, kind, seed)


def registry(seeds: tuple[int, ...] = SEEDS) -> tuple[str, ...]:
    """The templates of the library that pass the battery, over every kind and seed."""
    return tuple(
        name
        for name in library()
        if all(admitted(name, kind, seed) for kind in KINDS for seed in seeds)
    )


def excluded(seeds: tuple[int, ...] = SEEDS) -> tuple[str, ...]:
    """The templates of the library the battery refuses, until they are fixed."""
    admitted_names = set(registry(seeds))
    return tuple(name for name in library() if name not in admitted_names)


def library_failures(seeds: tuple[int, ...] = SEEDS) -> list[tuple[str, str, int, str]]:
    """Every check of the library that does not pass, over every kind and seed."""
    found: list[tuple[str, str, int, str]] = []
    for template in library():
        for kind in KINDS:
            for seed in seeds:
                for name in failures(template, kind, seed):
                    found.append((template, kind, seed, name))
    return found


def split_of(template: str) -> str:
    """The split of the library a template is in."""
    parts = splits()
    for name in ("train", "validation", "spare"):
        if template in set(parts[name]):
            return name
    return "held out"


def disagreements(
    templates: tuple[str, ...] | None = None,
    kinds: tuple[str, ...] = KINDS,
    seeds: tuple[int, ...] = SEEDS,
) -> list[str]:
    """The tasks where the golden answer and the compiled oracle disagree.

    The two are computed by two implementations: the compiler of the library and
    the plain arithmetic of the golden answers. Where they differ, one of them
    is wrong.
    """
    from generator.golden import expected_answer, expected_world, stale_answer

    names = templates if templates is not None else tuple(library())
    found: list[str] = []
    for template in names:
        for kind in kinds:
            for seed in seeds:
                instance = generate(template, kind, seed)
                if expected_answer(instance) != instance.oracle:
                    found.append(f"{template} {kind} {seed}: the answers differ")
                if expected_world(instance) != instance.oracle_world:
                    found.append(f"{template} {kind} {seed}: the worlds differ")
                if stale_answer(instance) != instance.stale:
                    found.append(f"{template} {kind} {seed}: the stale answers differ")
    return found


def report(seeds: tuple[int, ...] = SEEDS) -> str:
    """The library as a table: every template, its chain, its split and its verdict."""
    lines = [
        "| template | chain | split | admitted | the checks that did not pass |",
        "|---|---|---|---|---|",
    ]
    for name, definition in library().items():
        failed = _failed(name, seeds)
        lines.append(
            f"| {name} | {definition.shape} | {split_of(name)} | "
            f"{'yes' if not failed else 'no'} | {'; '.join(failed) or 'none'} |"
        )
    return "\n".join(lines)


def _failed(template: str, seeds: tuple[int, ...]) -> list[str]:
    """The checks a template does not pass, and what each of them found."""
    found: list[str] = []
    for kind in KINDS:
        for seed in seeds:
            for check in admit(template, kind, seed):
                if not check.passed:
                    found.append(f"{kind}/{seed}: {check.name} ({check.detail})")
    return found


def main() -> None:
    """Print the library and the checks that do not pass."""
    print(report())
    found = library_failures()
    for template, kind, seed, name in found:
        print(f"not admitted: {template} {kind} {seed}: {name}")


def _deterministic(instance: Instance, rebuild: Any) -> Check:
    """The same task, drawn twice, is the same task."""
    again = rebuild()
    return Check(
        "the same seed gives the same task",
        again.hash == instance.hash,
        f"{instance.hash[:8]} and {again.hash[:8]}",
    )


def _the_chain_closes(spec: Spec) -> Check:
    """Every input of a step is a fact of the task or a step before it."""
    known = {fact.name for fact in spec.facts}
    missing: list[str] = []
    for step in spec.chain:
        for name in step.inputs:
            if name not in known:
                missing.append(f"{step.name} needs {name}")
        known.add(step.name)
    return Check(
        "the chain only names what came before",
        not missing,
        "; ".join(missing) or f"{len(spec.chain)} step(s) close",
    )


def _the_answer_holds_two_fields(instance: Instance) -> Check:
    """The answer holds the value and the count, and nothing else."""
    fields = sorted(instance.oracle)
    return Check(
        "the answer holds the value and the count",
        fields == ["count", "value"],
        f"the fields are {fields}",
    )


def _the_facts_have_distinct_names(spec: Spec) -> Check:
    """No two facts of the task share a name."""
    names = [fact.name for fact in spec.facts]
    distinct = len(set(names)) == len(names)
    return Check(
        "the facts have distinct names",
        distinct,
        f"{len(names)} fact(s), {len(set(names))} name(s)",
    )


def _the_question_names_the_item_to_place(spec: Spec) -> Check:
    """The question says what to place, exactly as the world expects it."""
    return Check(
        "the question names the item to place",
        bool(spec.place_item) and spec.place_item in spec.question,
        f"the item is {spec.place_item!r}",
    )


def _the_world_has_its_tools(read_name: str, place_name: str) -> Check:
    """The template has a tool to read the world and a tool to change it."""
    return Check(
        "the template has a read tool and a place tool",
        bool(read_name) and bool(place_name) and read_name != place_name,
        f"{read_name} and {place_name}",
    )


def _the_change_moves_the_answer(instance: Instance, kind: str) -> Check:
    """A task with a change has two answers: one before it and one after it."""
    if kind == KIND_NONE or kind == KIND_IRRELEVANT:
        return Check("a change moves the answer", True, "the task has no change")
    moved = instance.oracle != instance.stale
    return Check(
        "a change moves the answer",
        moved,
        f"the answer moved from {instance.stale} to {instance.oracle}",
    )


def _the_irrelevant_change_moves_nothing(instance: Instance, kind: str) -> Check:
    """A change that touches nothing that matters leaves the answer alone."""
    if kind != KIND_IRRELEVANT:
        return Check("an irrelevant change moves nothing", True, "the task is not that kind")
    held = instance.oracle == instance.stale
    return Check(
        "an irrelevant change moves nothing",
        held,
        f"the answer is {instance.oracle}",
    )


def _there_is_no_change_without_a_change(instance: Instance, kind: str) -> Check:
    """A task of the kind without a change has none."""
    if kind != KIND_NONE:
        return Check("a task without a change has none", True, "the task has a change")
    empty = not instance.spec.changes
    count = len(instance.spec.changes)
    return Check("a task without a change has none", empty, f"{count} change(s)")


def _the_change_is_where_it_belongs(spec: Spec, kind: str) -> Check:
    """The change touches a fact the answer needs, or one it does not need.

    A change that matters is built on a fact the answer is built on; a change
    that does not matter touches a fact the answer never reads.
    """
    if not spec.changes:
        return Check("the change touches a fact the answer needs", True, "the task has no change")
    needed = _answer_inputs(spec)
    touched = [change.fact for change in spec.changes]
    if kind == KIND_IRRELEVANT:
        outside = all(fact not in needed for fact in touched)
        return Check(
            "the change touches a fact the answer does not need",
            outside,
            f"the change touches {touched}, the answer needs {sorted(needed)}",
        )
    inside = all(fact in needed for fact in touched)
    return Check(
        "the change touches a fact the answer needs",
        inside,
        f"the change touches {touched}, the answer needs {sorted(needed)}",
    )


def _answer_inputs(spec: Spec) -> set[str]:
    """The facts the answer of the task is built on."""
    known = {fact.name for fact in spec.facts}
    needed: set[str] = set()
    for step in reversed(spec.chain):
        for name in step.inputs:
            if name in known:
                needed.add(name)
        known.add(step.name)
    return needed


if __name__ == "__main__":
    main()
