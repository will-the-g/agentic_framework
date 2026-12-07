"""Instances: a task with its world, its schedule and the two answers it should get.

An instance is a pure function of (template, kind, seed): two generations give the
same bytes and the same hash. The world itself is built per trial, so no two
trials share any state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, cast

from generator.grammar import (
    KIND_IRRELEVANT,
    KIND_NONE,
    Change,
    Fact,
    Spec,
    Step,
    answer,
    changed_values,
    fact_values,
    world_state,
)
from generator.library import build_spec, knobs_for, template_names

TEMPLATES = template_names()


@dataclass(frozen=True)
class Instance:
    """One task: the spec, the question, and the two answers it should get."""

    spec: Spec
    question: str
    oracle: dict[str, float]
    stale: dict[str, float]
    oracle_world: dict[str, object]
    stale_world: dict[str, object]
    hash: str
    depth: int
    channel: str


def generate(template: str, kind: str, seed: int) -> Instance:
    """The instance of a task: a pure function of its template, kind and seed."""
    spec = spec_of(template, kind, seed)
    knobs = knobs_for(kind, seed)
    return instance_of_spec(spec, knobs.depth, knobs.channel)


def instance_of_spec(spec: Spec, depth: int, channel: str) -> Instance:
    """The instance of a task, from its spec.

    The sealed sets are built by the same code, so an instance of a sealed task
    holds the same oracle and the same stale answer as every other.
    """
    oracle = answer(spec, changed_values(spec))
    stale = answer(spec, fact_values(spec))
    return Instance(
        spec=spec,
        question=spec.question,
        oracle=oracle,
        stale=stale,
        oracle_world=world_state(spec, changed_values(spec)),
        stale_world=world_state(spec, fact_values(spec)),
        hash=instance_hash(spec, oracle, stale),
        depth=depth,
        channel=channel,
    )


def spec_of(template: str, kind: str, seed: int) -> Spec:
    """The task of a template: the sealed sets are out of reach while they are sealed."""
    from generator import sealed

    if sealed.is_sealed(template):
        sealed.require_freeze(f"build the task {template}")
        return sealed.build_spec(template, kind, seed)
    knobs = knobs_for(kind, seed)
    return _adjust(build_spec(template, kind, seed, knobs), kind)


def _adjust(spec: Spec, kind: str) -> Spec:
    """Make the change move the answer, or make the change bigger until it does.

    A change that leaves the answer alone would leave the oracle and the stale
    answer the same, and the task would test nothing.
    """
    if kind in (KIND_IRRELEVANT, KIND_NONE):
        return spec
    if _moves(spec):
        return spec
    base = fact_values(spec)
    for delta in (5.0, 25.0, 125.0, 625.0):
        changes = tuple(
            replace(change, value=base.get(change.fact, change.value) + delta)
            for change in spec.changes
        )
        candidate = replace(spec, changes=changes)
        if _moves(candidate):
            return candidate
    return spec


def _moves(spec: Spec) -> bool:
    """True when the change moves the answer."""
    return answer(spec, changed_values(spec)) != answer(spec, fact_values(spec))


def instance_hash(spec: Spec, oracle: dict[str, float], stale: dict[str, float]) -> str:
    """The hash of an instance: the same task always has the same hash."""
    payload = {
        "template": spec.template,
        "kind": spec.kind,
        "facts": [[fact.name, fact.value] for fact in spec.facts],
        "chain": [[step.name, step.kind, list(step.inputs)] for step in spec.chain],
        "changes": [
            [change.fact, change.value, change.turn, change.channel]
            for change in spec.changes
        ],
        "question": spec.question,
        "oracle": oracle,
        "stale": stale,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def spec_to_dict(spec: Spec) -> dict[str, object]:
    """The spec as plain data, so it can travel in the metadata of a sample."""
    return {
        "template": spec.template,
        "kind": spec.kind,
        "facts": [
            {"name": fact.name, "value": fact.value, "label": fact.label} for fact in spec.facts
        ],
        "chain": [
            {
                "name": step.name,
                "kind": step.kind,
                "inputs": list(step.inputs),
                "bands": [list(band) for band in step.bands],
            }
            for step in spec.chain
        ],
        "changes": [
            {
                "fact": change.fact,
                "value": change.value,
                "turn": change.turn,
                "channel": change.channel,
                "text": change.text,
            }
            for change in spec.changes
        ],
        "question": spec.question,
        "tolerance": spec.tolerance,
        "place_item": spec.place_item,
        "extra": dict(spec.extra),
    }


def spec_from_dict(data: dict[str, object]) -> Spec:
    """The spec of a sample, read back from its plain data."""
    return Spec(
        template=str(data["template"]),
        kind=str(data["kind"]),
        facts=tuple(
            Fact(str(fact["name"]), float(fact["value"]), str(fact["label"]))
            for fact in _rows(data, "facts")
        ),
        chain=tuple(
            Step(
                str(step["name"]),
                str(step["kind"]),
                tuple(str(name) for name in step["inputs"]),
                tuple(
                    (float(cast(Any, limit)), float(cast(Any, rate)))
                    for limit, rate in step["bands"]
                ),
            )
            for step in _rows(data, "chain")
        ),
        changes=tuple(
            Change(
                str(change["fact"]),
                float(change["value"]),
                int(change["turn"]),
                str(change["channel"]),
                str(change["text"]),
            )
            for change in _rows(data, "changes")
        ),
        question=str(data["question"]),
        tolerance=float(cast(Any, data["tolerance"])),
        place_item=str(data["place_item"]),
        extra=_numbers(data["extra"]),
    )


def _numbers(raw: Any) -> dict[str, float]:
    """The numbers of a mapping, read from plain data."""
    if not isinstance(raw, dict):
        raise ValueError("the spec holds no numbers")
    return {str(key): float(cast(Any, value)) for key, value in raw.items()}


def _rows(data: dict[str, object], name: str) -> list[dict[str, Any]]:
    """The rows of one part of the plain spec."""
    rows = data.get(name, [])
    if not isinstance(rows, list):
        raise ValueError(f"the spec holds no {name}")
    return [dict(row) for row in rows]
