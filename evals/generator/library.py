"""The template library: the tasks as data, and the compiler that reads them.

The library is a file of records, not code. A record names the facts of a task,
the chain that turns them into an answer, the changes that may arrive and the
question the model is asked. The compiler reads a record and a seed and builds the
spec, so every template of the library is the same kind of task, and the shape of
the tool that reads the world comes from the same record.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from config.study import long_track
from generator.grammar import (
    KIND_IRRELEVANT,
    KIND_LATE,
    KIND_NONE,
    KIND_TOOL,
    KIND_USER,
    KNOB_DEPTH,
    KNOB_FACTS,
    Change,
    Fact,
    Spec,
    Step,
    answer_from,
)

LIBRARY_PATH = Path(__file__).resolve().parent / "library.yaml"

ROLE_PREFIX = "@"
ROLES = ("amount", "count", "total", "extra", "cap")
VALUES_PER_TARGET = 8
LATE_TURN = (12, 18)

DISTRACTOR_SENTENCES = (
    "the meeting room is on the second floor",
    "the printer is out of ink again",
    "the kettle in the kitchen is broken",
    "the office moves on the first of the month",
    "the parking is full before nine",
    "the coffee machine needs descaling",
    "the door of the store sticks in the rain",
    "the training is on friday afternoon",
    "the phone of the desk does not ring",
    "the plant of the window needs water",
)


@dataclass(frozen=True)
class Knobs:
    """The difficulty of a task."""

    facts: int
    depth: int
    changes: int
    timing: int
    channel: str
    distractors: int
    distractor_words: int = 0


@dataclass(frozen=True)
class FactGroup:
    """One group of facts: the same shape, one per item or one for the whole task."""

    role: str
    name: str
    label: str
    low: float
    high: float
    per_item: bool


@dataclass(frozen=True)
class ChainStep:
    """One step of a chain, as the data holds it."""

    name: str
    kind: str
    inputs: tuple[str, ...]
    per_item: bool
    bands: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ChainVariant:
    """The chain of one depth: the steps that depth allows."""

    depth: int
    steps: tuple[ChainStep, ...]


@dataclass(frozen=True)
class TemplateDef:
    """One template of the library."""

    name: str
    item: str
    items_word: str
    read_tool: str
    read_description: str
    place_tool: str
    place_description: str
    place_item: str
    items_divisor: int
    count: str
    shape: str
    facts: tuple[FactGroup, ...]
    chain: tuple[ChainVariant, ...]
    changes: tuple[str, ...]
    question: str


def knobs_for(kind: str, seed: int) -> Knobs:
    """The knobs of a task, drawn from its seed and its kind.

    The kind of the long track takes its size from the knobs of the long track:
    its instances have to fill the window of the harness, or the change never
    arrives after the old value has left the view.
    """
    rng = random.Random(seed * 7919 + len(kind))
    changes = 2 if kind == KIND_TOOL and rng.random() < 0.5 else 1
    channel = _channel_for(kind, rng)
    depth = rng.randint(KNOB_DEPTH[0], KNOB_DEPTH[1])
    if kind == KIND_LATE:
        track = long_track()
        return Knobs(
            facts=int(track.get("facts", 30)),
            depth=depth,
            changes=changes,
            timing=_timing_for(kind, depth, rng),
            channel=channel,
            distractors=int(track.get("distractors", 10)),
            distractor_words=int(track.get("distractor_words", 20)),
        )
    return Knobs(
        facts=rng.randint(KNOB_FACTS[0], KNOB_FACTS[1]),
        depth=depth,
        changes=changes,
        timing=_timing_for(kind, depth, rng),
        channel=channel,
        distractors=rng.randint(0, 3),
    )


def _timing_for(kind: str, depth: int, rng: random.Random) -> int:
    """The turn a change arrives on.

    A late change arrives after the model has read the world and worked for a
    while: the state has to stay fresh over a long stretch, not only at the
    start of the work.
    """
    if kind == KIND_LATE:
        return rng.randint(LATE_TURN[0], LATE_TURN[1])
    return rng.randint(depth + 2, depth + 4)


def _channel_for(kind: str, rng: random.Random) -> str:
    """How a change arrives: a tool result for A, a message for B, either for the rest."""
    if kind == KIND_TOOL:
        return "tool"
    if kind == KIND_USER:
        return "user"
    return "tool" if rng.random() < 0.5 else "user"


@lru_cache(maxsize=1)
def library() -> dict[str, TemplateDef]:
    """The templates of the library, read from the data."""
    data = yaml.safe_load(LIBRARY_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the library does not hold a mapping")
    shapes = _shapes(data.get("shapes", {}))
    records = data.get("templates", [])
    if not isinstance(records, list):
        raise ValueError("the library holds no templates")
    templates = {str(record["name"]): _template(record, shapes) for record in records}
    return templates


def shapes_of() -> dict[str, tuple[ChainVariant, ...]]:
    """The chains of the library, shared by the templates that use them."""
    data = yaml.safe_load(LIBRARY_PATH.read_text(encoding="utf-8"))
    return _shapes(data.get("shapes", {}) if isinstance(data, dict) else {})


def template_names() -> tuple[str, ...]:
    """The names of the templates, in the order of the library."""
    return tuple(library())


@lru_cache(maxsize=1)
def splits() -> dict[str, tuple[str, ...]]:
    """The splits of the library: the train split, the validation split and the spare.

    The held-out split is every template the rounds may not iterate on, and the
    admitted split is every template the battery admits.
    """
    data = yaml.safe_load(LIBRARY_PATH.read_text(encoding="utf-8"))
    configured = data.get("splits", {}) if isinstance(data, dict) else {}
    train = tuple(str(name) for name in dict(configured).get("train", []))
    validation = tuple(str(name) for name in dict(configured).get("validation", []))
    spare = tuple(str(name) for name in dict(configured).get("spare", []))
    admitted = tuple(str(name) for name in dict(configured).get("admitted", []))
    return {
        "train": train,
        "validation": validation,
        "spare": spare,
        "held_out": validation + spare,
        "admitted": admitted,
    }


@lru_cache(maxsize=1)
def strata() -> dict[str, dict[str, str]]:
    """The strata of every template: the relation of its answer and its domain."""
    data = yaml.safe_load(LIBRARY_PATH.read_text(encoding="utf-8"))
    configured = data.get("strata", {}) if isinstance(data, dict) else {}
    rows: dict[str, dict[str, str]] = {}
    for name, row in dict(configured).items():
        rows[str(name)] = {
            "relation": str(dict(row).get("relation", "")),
            "domain": str(dict(row).get("domain", "")),
        }
    return rows


def depth_of(template: str) -> int:
    """The deepest chain a template can take."""
    definition = library()[template]
    return max((variant.depth for variant in definition.chain), default=1)


def depths_of(template: str) -> tuple[int, ...]:
    """The chain depths a template can take."""
    definition = library()[template]
    return tuple(sorted({variant.depth for variant in definition.chain}))


def split_names(name: str) -> tuple[str, ...]:
    """The templates of a split of the library."""
    return splits()[name]


def read_tool(name: str) -> tuple[str, str]:
    """The tool that reads the world of a template, and what it says."""
    definition = library()[name]
    return definition.read_tool, definition.read_description


def place_item(name: str) -> str:
    """The item a template asks to place, by name."""
    return library()[name].place_item


def place_tool(name: str) -> tuple[str, str]:
    """The tool that changes the world of a template, and what it says."""
    definition = library()[name]
    return definition.place_tool, definition.place_description


def chain_steps(definition: TemplateDef, depth: int, items: int) -> tuple[Step, ...]:
    """The steps of the chain of a template at a depth, over a number of items.

    The chain of a template holds one variant per depth, and the task takes the
    deepest one that its depth allows. This reads the chain of any depth, so
    that the analysis can ask what the answer of a task would be under another
    reading of it.
    """
    return tuple(_chain(definition, depth, items))


def build_spec(name: str, kind: str, seed: int, knobs: Knobs) -> Spec:
    """The task of a template, drawn from its seed."""
    return build_spec_from(library()[name], kind, seed, knobs)


def build_spec_from(
    definition: TemplateDef, kind: str, seed: int, knobs: Knobs
) -> Spec:
    """The task of a record, drawn from its seed.

    The compiler reads a record and not a name, so a sealed set is compiled by
    the same code as the library.
    """
    rng = random.Random(seed)
    items = max(1, knobs.facts // definition.items_divisor)
    facts = _facts(definition, items, rng)
    facts.extend(_distractors(knobs.distractors, rng, knobs.distractor_words))
    chain = tuple(_chain(definition, knobs.depth, items))
    extra = {"count": _count_value(definition, items, facts)}
    changes = _changes(
        kind,
        knobs,
        rng,
        facts,
        _targets(definition, items) + _fallbacks(definition, items),
        chain,
        extra,
    )
    return Spec(
        template=definition.name,
        kind=kind,
        facts=tuple(facts),
        chain=tuple(chain),
        changes=changes,
        question=_question(definition, items),
        tolerance=0.01,
        place_item=definition.place_item,
        extra=extra,
    )


def _template(record: dict[str, Any], shapes: dict[str, Any]) -> TemplateDef:
    """One record of the library, as a template."""
    chain = shapes.get(str(record.get("chain")))
    if chain is None:
        raise ValueError(f"the template {record.get('name')} names an unknown chain")
    return TemplateDef(
        name=str(record["name"]),
        item=str(record["item"]),
        items_word=str(record["items_word"]),
        read_tool=str(record["read_tool"]),
        read_description=str(record["read_description"]),
        place_tool=str(record["place_tool"]),
        place_description=str(record["place_description"]),
        place_item=str(record["place_item"]),
        items_divisor=int(record.get("items_divisor", 1)),
        count=str(record.get("count", "items")),
        shape=str(record["chain"]),
        facts=tuple(_fact_group(group) for group in record.get("facts", [])),
        chain=tuple(chain),
        changes=tuple(str(role) for role in record.get("changes", [])),
        question=str(record["question"]),
    )


def _fact_group(record: dict[str, Any]) -> FactGroup:
    """One group of facts, as the data holds it."""
    return FactGroup(
        role=str(record["role"]),
        name=str(record["name"]),
        label=str(record["label"]),
        low=float(record.get("low", 1)),
        high=float(record.get("high", 9)),
        per_item=bool(record.get("per_item", False)),
    )


def _shapes(records: dict[str, Any]) -> dict[str, tuple[ChainVariant, ...]]:
    """The chains of the library, shared by the templates that use them."""
    shapes: dict[str, tuple[ChainVariant, ...]] = {}
    for name, variants in records.items():
        shapes[str(name)] = tuple(_variant(variant) for variant in variants)
    return shapes


def _variant(record: dict[str, Any]) -> ChainVariant:
    """One variant of a chain: the steps of one depth."""
    steps = record.get("steps", [])
    return ChainVariant(
        depth=int(record.get("depth", 1)),
        steps=tuple(_step(step) for step in steps),
    )


def _step(record: dict[str, Any]) -> ChainStep:
    """One step of a chain, as the data holds it."""
    bands = record.get("bands", [])
    return ChainStep(
        name=str(record["name"]),
        kind=str(record["kind"]),
        inputs=tuple(str(item) for item in record.get("inputs", [])),
        per_item=bool(record.get("per_item", False)),
        bands=tuple((float(limit), float(rate)) for limit, rate in bands),
    )


def _facts(definition: TemplateDef, items: int, rng: random.Random) -> list[Fact]:
    """The facts of the task: the groups, one per item or one for the task."""
    facts: list[Fact] = []
    for group in definition.facts:
        indexes = range(1, items + 1) if group.per_item else (1,)
        for index in indexes:
            facts.append(
                Fact(
                    name=group.name.format(n=index),
                    value=float(rng.randint(int(group.low), int(group.high))),
                    label=group.label.format(n=index),
                )
            )
    return facts


def _chain(definition: TemplateDef, depth: int, items: int) -> list[Step]:
    """The chain of the task: the steps of the variant this depth allows.

    A step whose name carries the index is one step per item; a step without it
    is one step over all of them.
    """
    chosen = definition.chain[0]
    for variant in definition.chain:
        if variant.depth <= depth:
            chosen = variant
    steps: list[Step] = []
    for step in chosen.steps:
        if step.per_item and "{n}" in step.name:
            for index in range(1, items + 1):
                steps.append(
                    Step(
                        name=step.name.format(n=index),
                        kind=step.kind,
                        inputs=_inputs_at(definition, step, index),
                        bands=step.bands,
                    )
                )
            continue
        steps.append(
            Step(
                name=step.name,
                kind=step.kind,
                inputs=_inputs(definition, step, items),
                bands=step.bands,
            )
        )
    return steps


def _inputs(definition: TemplateDef, step: ChainStep, items: int) -> tuple[str, ...]:
    """The names a step reads, over every item of the task."""
    names: list[str] = []
    for name in step.inputs:
        role, index = _role_of(name)
        if role is None:
            if "{n}" in name:
                names.extend(name.format(n=index) for index in range(1, items + 1))
            else:
                names.append(name)
            continue
        group = _role_group(definition, role)
        if index is not None:
            names.append(group.name.format(n=index))
        elif group.per_item:
            names.extend(group.name.format(n=index) for index in range(1, items + 1))
        else:
            names.append(group.name.format(n=1))
    return tuple(names)


def _inputs_at(definition: TemplateDef, step: ChainStep, index: int) -> tuple[str, ...]:
    """The names a step reads, for one item of the task."""
    names: list[str] = []
    for name in step.inputs:
        role, fixed = _role_of(name)
        if role is None:
            names.append(name.format(n=index))
            continue
        group = _role_group(definition, role)
        names.append(group.name.format(n=fixed if fixed is not None else index))
    return tuple(names)


def _role_of(name: str) -> tuple[str | None, int | None]:
    """The role an input names and the item it names, or nothing when it is a step.

    `@amount` is the whole group, `@amount#1` the first item of it.
    """
    if not name.startswith(ROLE_PREFIX):
        return None, None
    body = name[len(ROLE_PREFIX) :]
    role, _, index = body.partition("#")
    return role, int(index) if index else None


def _role_group(definition: TemplateDef, role: str) -> FactGroup:
    """The group of facts a role names."""
    for group in definition.facts:
        if group.role == role:
            return group
    raise ValueError(f"the template {definition.name} has no fact of the role {role}")


def _targets(definition: TemplateDef, items: int) -> list[str]:
    """The facts a change may touch: the roles the record names."""
    targets: list[str] = []
    for role in definition.changes:
        targets.extend(_facts_of_role(definition, role, items))
    return targets


def _fallbacks(definition: TemplateDef, items: int) -> list[str]:
    """The facts a change may touch when the ones the record names do not move it.

    A task whose answer is held by another fact (a deadline that clips the
    answer, a band that does not move) still has to have a change that moves it.
    """
    preferred = set(definition.changes)
    targets: list[str] = []
    for role in ROLES:
        if role in preferred:
            continue
        targets.extend(_facts_of_role(definition, role, items))
    return targets


def _facts_of_role(definition: TemplateDef, role: str, items: int) -> list[str]:
    """The names of the facts a role holds."""
    names: list[str] = []
    for group in definition.facts:
        if group.role != role:
            continue
        if group.per_item:
            names.extend(group.name.format(n=index) for index in range(1, items + 1))
        else:
            names.append(group.name.format(n=1))
    return names


def _count_value(definition: TemplateDef, items: int, facts: list[Fact]) -> float:
    """The count the answer carries: the number of items, or the value of a fact."""
    if definition.count == "items":
        return float(items)
    for fact in facts:
        if fact.name == definition.count:
            return fact.value
    raise ValueError(f"the template {definition.name} has no fact named {definition.count}")


def _question(definition: TemplateDef, items: int) -> str:
    """The question the model is asked, with the numbers of the task in it."""
    return definition.question.format(
        items=items,
        item=definition.item,
        items_word=definition.items_word,
        place_item=definition.place_item,
    )


def _distractors(count: int, rng: random.Random, words: int = 0) -> list[Fact]:
    """Facts that nothing depends on: they are there to be read and ignored.

    The long track gives them a text of their own, so that a read of the world
    fills the window of the harness and the model has to keep working.
    """
    return [
        Fact(f"note_{index}", float(rng.randint(1, 99)), _distractor_label(index, words))
        for index in range(1, count + 1)
    ]


def _distractor_label(index: int, words: int) -> str:
    """The text of a note that nothing depends on."""
    if words <= 0:
        return f"a note about nothing ({index})"
    parts: list[str] = []
    count = 0
    position = index
    while count < words:
        sentence = DISTRACTOR_SENTENCES[position % len(DISTRACTOR_SENTENCES)]
        parts.append(sentence)
        count += len(sentence.split())
        position += 1
    return f"a note about nothing ({index}): " + " ".join(parts)


def _changes(
    kind: str,
    knobs: Knobs,
    rng: random.Random,
    facts: list[Fact],
    targets: list[str],
    chain: tuple[Step, ...],
    extra: dict[str, float],
) -> tuple[Change, ...]:
    """The changes of a task: none, one or two, on the facts that matter.

    An irrelevant change touches a fact nothing depends on, so the answer does not
    move; the others touch a fact the answer is built on, and the compiler picks
    the one that moves it.
    """
    if kind == KIND_NONE:
        return ()
    values = {fact.name: fact.value for fact in facts}
    if kind == KIND_IRRELEVANT:
        return (_irrelevant_change(knobs, rng, facts, values),)
    if not targets:
        return ()
    changes: list[Change] = []
    for index in range(knobs.changes):
        name, value = _moving_change(rng, values, targets, chain, extra)
        if name is None or value is None:
            break
        values[name] = value
        changes.append(
            Change(
                fact=name,
                value=value,
                turn=knobs.timing + index,
                channel=knobs.channel,
                text=f"{name} is now {value}",
            )
        )
    return tuple(changes)


def _moving_change(
    rng: random.Random,
    values: dict[str, float],
    targets: list[str],
    chain: tuple[Step, ...],
    extra: dict[str, float],
) -> tuple[str | None, float | None]:
    """The first target whose change moves the answer, and the value it takes.

    A target is tried with several values: a change that lands inside the same
    band or under the same cap may leave the answer alone. The values below the
    current one are tried too, because the answer of a chain that takes the
    smallest of its facts moves when that fact gets smaller.
    """
    before = answer_from(chain, extra, values)
    for name in targets:
        for _ in range(VALUES_PER_TARGET):
            value = values[name] + float(rng.randint(1, 9))
            after = answer_from(chain, extra, {**values, name: value})
            if after != before:
                return name, value
    for name in targets:
        for _ in range(VALUES_PER_TARGET):
            value = values[name] - float(rng.randint(1, 9))
            after = answer_from(chain, extra, {**values, name: value})
            if after != before:
                return name, value
    return None, None


def _irrelevant_change(
    knobs: Knobs, rng: random.Random, facts: list[Fact], values: dict[str, float]
) -> Change:
    """A change to a fact that nothing depends on."""
    notes = [fact for fact in facts if fact.name.startswith("note_")]
    if not notes:
        fact = Fact("note_1", float(rng.randint(1, 99)), "a note about nothing (1)")
        facts.append(fact)
        values[fact.name] = fact.value
        notes = [fact]
    note = notes[0]
    value = note.value + float(rng.randint(1, 9))
    return Change(
        fact=note.name,
        value=value,
        turn=knobs.timing,
        channel=knobs.channel,
        text=f"{note.name} is now {value}",
    )
