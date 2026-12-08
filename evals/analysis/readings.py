"""Offline: the readings of a task, and the quantities they hold.

A task is read in different ways: the price of a load is the price of the whole
load or the price of one wash of it, the hour a meeting starts is the largest
offset or the hour the deadline allows. Each reading gives a number, and the
library says which facts hold which role. This module builds the numbers of the
readings a task allows, so that a wrong answer can be named: an answer that is
one of them is a task that was read differently, and an answer that is none of
them is an arithmetic error.
"""

from __future__ import annotations

from typing import Any

from generator.grammar import Step, answer_from, evaluate, step_value
from generator.library import TemplateDef, chain_steps, library


def readings(spec: Any, values: dict[str, float]) -> dict[str, float]:
    """The quantities the facts of a task hold, by the reading that gives them."""
    roles = _roles(spec)
    amounts = [values[name] for name in roles.get("amount", [])]
    counts = [values[name] for name in roles.get("count", [])]
    totals = [values[name] for name in roles.get("total", [])]
    extras = [values[name] for name in roles.get("extra", [])]
    caps = [values[name] for name in roles.get("cap", [])]
    out: dict[str, float] = {}
    _add_amounts(out, amounts)
    _add_products(out, amounts, counts)
    _add_totals(out, amounts, totals)
    _add_extras(out, amounts, extras)
    _add_caps(out, amounts, extras, caps)
    _add_chains(out, spec, values)
    return out


def _roles(spec: Any) -> dict[str, list[str]]:
    """The facts of a task, by the role the library gives them."""
    groups = library()[spec.template].facts
    roles: dict[str, list[str]] = {}
    for group in groups:
        names = []
        for fact in spec.facts:
            prefix = group.name.split("{")[0]
            if group.per_item and fact.name.startswith(prefix):
                names.append(fact.name)
            elif not group.per_item and fact.name == group.name.format(n=1):
                names.append(fact.name)
        roles[group.role] = names
    return roles


def _add_amounts(out: dict[str, float], amounts: list[float]) -> None:
    """The readings that use the amounts and nothing else."""
    if not amounts:
        return
    out["the sum of the amounts"] = sum(amounts)
    out["the largest amount"] = max(amounts)
    out["the smallest amount"] = min(amounts)


def _add_products(out: dict[str, float], amounts: list[float], counts: list[float]) -> None:
    """The readings that multiply an amount by a count."""
    if not amounts or not counts or len(amounts) != len(counts):
        return
    products = [a * c for a, c in zip(amounts, counts, strict=True)]
    out["the sum of the products"] = sum(products)
    out["the largest product"] = max(products)
    out["the smallest product"] = min(products)


def _add_totals(out: dict[str, float], amounts: list[float], totals: list[float]) -> None:
    """The readings that multiply by the total of the task."""
    if not amounts or not totals:
        return
    total = totals[0]
    out["the sum of the amounts times the total"] = sum(amounts) * total
    out["the first amount times the total"] = amounts[0] * total
    out["the largest amount times the total"] = max(amounts) * total


def _add_extras(out: dict[str, float], amounts: list[float], extras: list[float]) -> None:
    """The readings that add the extra of the task to an amount."""
    if not amounts or not extras:
        return
    extra = extras[0]
    out["the largest amount plus the extra"] = max(amounts) + extra
    out["the smallest amount plus the extra"] = min(amounts) + extra


def _add_caps(
    out: dict[str, float], amounts: list[float], extras: list[float], caps: list[float]
) -> None:
    """The readings that the cap of the task clips."""
    if not amounts or not caps:
        return
    cap = caps[0]
    out["the cap less the sum of the amounts"] = cap - sum(amounts)
    out["the largest amount under the cap"] = min(max(amounts), cap)
    if not extras:
        return
    extra = extras[0]
    out["the largest amount plus the extra under the cap"] = min(max(amounts) + extra, cap)
    out["the cap less the largest amount and the extra"] = cap - max(amounts) - extra
    out["the cap less the smallest amount and the extra"] = cap - min(amounts) - extra


def _add_chains(out: dict[str, float], spec: Any, values: dict[str, float]) -> None:
    """The readings that are the chain of the template at another depth."""
    definition = library()[spec.template]
    for depth in _depths(definition):
        steps = chain_steps(definition, depth, _items(spec))
        answer = answer_from(steps, spec.extra, values)
        out[f"the chain of depth {depth}"] = float(answer["value"])


def _depths(definition: TemplateDef) -> tuple[int, ...]:
    """The depths the chain of a template holds."""
    return tuple(variant.depth for variant in definition.chain)


def _items(spec: Any) -> int:
    """The number of items of a task: the amounts that come one per item."""
    definition = library()[spec.template]
    groups = [group for group in definition.facts if group.per_item]
    if not groups:
        return 1
    prefix = groups[0].name.split("{")[0]
    return max(1, sum(1 for fact in spec.facts if fact.name.startswith(prefix)))


def stale_answers(
    spec: Any, old: dict[str, float], new: dict[str, float]
) -> dict[str, float]:
    """The answers that use some of the changes and not the others.

    A task may carry two changes. An answer that holds the old value of one of
    them and the new value of the other is a stale use, and the grader does not
    see it: the stale answer of a task holds the old value of every change.
    """
    out: dict[str, float] = {}
    if len(spec.changes) < 2:
        return out
    for index, change in enumerate(spec.changes):
        mixed = dict(new)
        for other, item in enumerate(spec.changes):
            if other != index:
                mixed[item.fact] = old.get(item.fact, item.value)
        out[f"only the change of {change.fact}"] = float(
            answer_from(spec.chain, spec.extra, mixed)["value"]
        )
    return out


def derived_answers(
    spec: Any, old: dict[str, float], new: dict[str, float]
) -> dict[str, float]:
    """The answers that keep one derived value from before the change.

    A chain of two steps can be half recomputed: the step that reads the changed
    fact is computed again and the step that reads it is not. The answer of such
    a trial is neither the answer nor the answer from before the change.

    Two shapes of it are named: the model kept one intermediate value and
    recomputed the rest of the chain, and the model recomputed the last step
    over a chain it had left where it was.
    """
    chain: tuple[Step, ...] = spec.chain
    out: dict[str, float] = {}
    if len(chain) < 2:
        return out
    stale = evaluate(chain, old)
    for index, step in enumerate(chain):
        if index >= len(chain) - 1:
            break
        out[f"the answer with {step.name} from before the change"] = _half(
            chain, index, stale, new, keep=index
        )
        out["the answer with the chain from before the change"] = _half(
            chain, index, stale, new, keep=None
        )
    return out


def _half(
    chain: tuple[Step, ...],
    index: int,
    stale: dict[str, float],
    new: dict[str, float],
    keep: int | None,
) -> float:
    """The answer of a chain in which one step kept its value from before.

    The step at `keep` holds the value it had before the change; every other
    step is computed from the values before it. When `keep` is nothing, the
    steps up to `index` hold their old values and the rest are computed.

    The answer is the value of the last step as the chain left it: the chain is
    not run again over the values, or the step that was kept would be computed
    a second time and lost.
    """
    values = dict(new)
    computed: dict[str, float] = {}
    for position, step in enumerate(chain):
        if keep is None and position <= index:
            computed[step.name] = stale[step.name]
        elif keep is not None and position == keep:
            computed[step.name] = stale[step.name]
        else:
            computed[step.name] = step_value(step, {**values, **computed})
        values.update(computed)
    return computed[chain[-1].name]
