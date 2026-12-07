"""The golden answers of the sealed sets, computed by plain arithmetic.

The answers of the sealed templates are computed here, from the facts and the
question alone: the compiler of the library is not read, so a bug in it cannot
hide in the answers of the sealed set. Every solver reads the facts by name and
does the arithmetic of its template by hand.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from generator.grammar import Spec  # noqa: F401

Solver = Callable[[dict[str, float], int, str], dict[str, float]]

SOLVERS: dict[str, Solver] = {}


def solver(name: str) -> Solver:
    """The solver of a sealed template."""
    if name not in SOLVERS:
        raise KeyError(f"the sealed sets hold no golden solver for {name}")
    return SOLVERS[name]


def expected_answer(instance: Any) -> dict[str, float]:
    """The answer a sealed task should get."""
    spec = instance.spec
    return solver(spec.template)(_values(spec), instance.depth, spec.question)


def stale_answer(instance: Any) -> dict[str, float]:
    """The answer the world gave before the change."""
    spec = instance.spec
    return solver(spec.template)(_initial(spec), instance.depth, spec.question)


def _values(spec: Spec) -> dict[str, float]:
    """The values of the world after the changes."""
    values = {fact.name: fact.value for fact in spec.facts}
    for change in spec.changes:
        values[change.fact] = change.value
    return values


def _initial(spec: Spec) -> dict[str, float]:
    """The values of the world before any change."""
    return {fact.name: fact.value for fact in spec.facts}


def _count(question: str) -> float:
    """The number of items the question names: its first whole number."""
    import re

    found = re.search(r"\d+", question)
    if found is None:
        raise ValueError("the question names no number of items")
    return float(found.group())


def _indices(values: dict[str, float], prefix: str) -> list[int]:
    """The numbers of the facts named <prefix>_<n>, smallest first."""
    numbers: list[int] = []
    for name in values:
        if not name.startswith(f"{prefix}_"):
            continue
        tail = name[len(prefix) + 1 :]
        if tail.isdigit():
            numbers.append(int(tail))
    return sorted(numbers)


def _answered(value: float, question: str) -> dict[str, float]:
    """The answer a value makes, with the number of items the question names."""
    return {"value": value, "count": _count(question)}


def _rate(weight: float) -> float:
    """The rate of the band the weight falls in."""
    for limit, band_rate in ((10.0, 2.5), (25.0, 1.8), (100.0, 1.2)):
        if weight <= limit:
            return band_rate
    return 1.2


def _register(name: str) -> Callable[[Solver], Solver]:
    """The decorator that puts a solver in the table."""

    def wrap(function: Solver) -> Solver:
        SOLVERS[name] = function
        return function

    return wrap


@_register("garden_beds")
def garden_beds(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The garden needs the hours of work times the sets of tools of every bed."""
    total = sum(
        values[f"hours_{n}"] * values[f"tools_{n}"] for n in _indices(values, "hours")
    )
    return _answered(total, question)


@_register("lab_samples")
def lab_samples(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The laboratory runs the samples of every bench."""
    total = sum(values[f"samples_{n}"] for n in _indices(values, "samples"))
    return _answered(total, question)


@_register("farm_crates")
def farm_crates(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The crates of every row, times the number of rows."""
    crates = sum(values[f"crates_{n}"] for n in _indices(values, "crates"))
    return _answered(crates * values["rows"], question)


@_register("malthouse_batches")
def malthouse_batches(
    values: dict[str, float], depth: int, question: str
) -> dict[str, float]:
    """The kilos of malt times the sacks of every batch."""
    total = sum(
        values[f"malt_{n}"] * values[f"sacks_{n}"] for n in _indices(values, "malt")
    )
    return _answered(total, question)


@_register("tailor_fabric")
def tailor_fabric(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The metres of cloth times the layers of every garment."""
    total = sum(
        values[f"cloth_{n}"] * values[f"layers_{n}"] for n in _indices(values, "cloth")
    )
    return _answered(total, question)


@_register("cinema_screenings")
def cinema_screenings(
    values: dict[str, float], depth: int, question: str
) -> dict[str, float]:
    """The last screen starts at its hour plus the setup it needs."""
    starts = [values[f"start_{n}"] for n in _indices(values, "start")]
    if depth == 1:
        return _answered(max(starts), question)
    latest = [start + values["setup"] for start in starts]
    return _answered(max(latest), question)


@_register("nursery_plants")
def nursery_plants(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The nursery ships the plants of every tray."""
    total = sum(values[f"plants_{n}"] for n in _indices(values, "plants"))
    return _answered(total, question)


@_register("bike_parts")
def bike_parts(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The parts of every wheel, times the number of wheels."""
    parts = sum(values[f"parts_{n}"] for n in _indices(values, "parts"))
    return _answered(parts * values["wheels"], question)


@_register("ceramic_glaze")
def ceramic_glaze(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The clay of one pot, priced by the band of its weight."""
    clay = values["clay"]
    if depth == 1:
        return _answered(clay * values["pots"], question)
    cost = _rate(clay) * clay
    if depth == 2:
        return _answered(cost, question)
    return _answered(cost * values["pots"], question)


@_register("telecom_plan")
def telecom_plan(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The price of one line times the number of lines."""
    return _answered(values["price_per_line"] * values["lines"], question)


@_register("hardware_drill")
def hardware_drill(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The weight of one box, priced by the band of its weight."""
    weight = values["box_weight"]
    if depth == 1:
        return _answered(weight * values["boxes"], question)
    cost = _rate(weight) * weight
    if depth == 2:
        return _answered(cost, question)
    return _answered(cost * values["boxes"], question)


@_register("photo_prints")
def photo_prints(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The price of one print times the number of prints."""
    return _answered(values["price_per_print"] * values["prints"], question)


@_register("insurance_premium")
def insurance_premium(
    values: dict[str, float], depth: int, question: str
) -> dict[str, float]:
    """The largest premium of the policies."""
    premiums = [values[f"premium_{n}"] for n in _indices(values, "premium")]
    return _answered(max(premiums), question)


@_register("vineyard_harvest")
def vineyard_harvest(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The smallest barrel of the harvest."""
    litres = [values[f"litres_{n}"] for n in _indices(values, "litres")]
    return _answered(min(litres), question)


@_register("confectionery_box")
def confectionery_box(
    values: dict[str, float], depth: int, question: str
) -> dict[str, float]:
    """The largest box of sweets."""
    sweets = [values[f"sweets_{n}"] for n in _indices(values, "sweets")]
    return _answered(max(sweets), question)


@_register("vet_supplies")
def vet_supplies(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The budget less the prices of the orders."""
    spent = sum(values[f"price_{n}"] for n in _indices(values, "price"))
    return _answered(values["budget"] - spent, question)


@_register("forest_timber")
def forest_timber(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The budget less the prices of the loads."""
    spent = sum(values[f"price_{n}"] for n in _indices(values, "price"))
    return _answered(values["budget"] - spent, question)


@_register("clinic_shift")
def clinic_shift(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The last patient is seen at the latest arrival plus the visit, before closing."""
    arrivals = [values[f"arrival_{n}"] for n in _indices(values, "arrival")]
    if depth == 1:
        return _answered(max(arrivals), question)
    latest = [arrival + values["visit"] for arrival in arrivals]
    if depth == 2:
        return _answered(max(latest), question)
    return _answered(min(max(latest), values["closing"]), question)


@_register("pottery_order")
def pottery_order(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The firing hours times the plates of every kiln."""
    total = sum(
        values[f"hours_{n}"] * values[f"plates_{n}"] for n in _indices(values, "hours")
    )
    return _answered(total, question)


@_register("brewery_malt")
def brewery_malt(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The kilograms of malt of every vat."""
    total = sum(values[f"malt_{n}"] for n in _indices(values, "malt"))
    return _answered(total, question)


@_register("bicycle_rental")
def bicycle_rental(
    values: dict[str, float], depth: int, question: str
) -> dict[str, float]:
    """The daily rates of the bicycles together, times the days of the season."""
    rates = sum(values[f"rate_{n}"] for n in _indices(values, "rate"))
    return _answered(rates * values["days"], question)


@_register("pharmacy_order")
def pharmacy_order(
    values: dict[str, float], depth: int, question: str
) -> dict[str, float]:
    """The largest number of tablets in a bottle."""
    tablets = [values[f"tablets_{n}"] for n in _indices(values, "tablets")]
    return _answered(max(tablets), question)


@_register("planetarium_shows")
def planetarium_shows(
    values: dict[str, float], depth: int, question: str
) -> dict[str, float]:
    """The shortest show of the planetarium."""
    minutes = [values[f"minutes_{n}"] for n in _indices(values, "minutes")]
    return _answered(min(minutes), question)


@_register("costume_fabric")
def costume_fabric(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The stock of cloth less the metres every costume needs."""
    needed = sum(values[f"fabric_{n}"] for n in _indices(values, "fabric"))
    return _answered(values["stock"] - needed, question)


@_register("pizzeria_oven")
def pizzeria_oven(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The dough times the trays of every oven."""
    total = sum(
        values[f"dough_{n}"] * values[f"trays_{n}"] for n in _indices(values, "dough")
    )
    return _answered(total, question)


@_register("sculpture_gallery")
def sculpture_gallery(
    values: dict[str, float], depth: int, question: str
) -> dict[str, float]:
    """The sculptures of every plinth."""
    total = sum(values[f"sculptures_{n}"] for n in _indices(values, "sculptures"))
    return _answered(total, question)


@_register("harbour_crane")
def harbour_crane(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The price of one lift times the number of lifts."""
    return _answered(values["price_per_lift"] * values["lifts"], question)


@_register("cidery_cellar")
def cidery_cellar(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The largest cask of cider."""
    litres = [values[f"litres_{n}"] for n in _indices(values, "litres")]
    return _answered(max(litres), question)


@_register("rope_factory")
def rope_factory(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The budget less the prices of the orders."""
    spent = sum(values[f"price_{n}"] for n in _indices(values, "price"))
    return _answered(values["budget"] - spent, question)


@_register("radio_studio")
def radio_studio(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The last guest is seen at the latest arrival plus the talk, before closing."""
    arrivals = [values[f"arrival_{n}"] for n in _indices(values, "arrival")]
    if depth == 1:
        return _answered(max(arrivals), question)
    latest = [arrival + values["talk"] for arrival in arrivals]
    if depth == 2:
        return _answered(max(latest), question)
    return _answered(min(max(latest), values["closing"]), question)
