"""The golden answers: the expected answer of every task, computed a second way.

The harness computes the answer of a task with the compiler of the library: a chain
of steps that turns the facts into a value. A bug in that compiler would make the
oracle and the grader wrong in the same way, and no test of the harness would see
it. The answers here come from plain arithmetic written per template, from the
question the task asks and the facts it holds, and from nothing else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from generator.grammar import Spec
from generator.instances import Instance, generate

GOLDEN_PATH = Path(__file__).resolve().parent / "golden.json"

TEMPLATES = (
    "trip_budget",
    "meeting_schedule",
    "shipping_cost",
    "trip_distance",
    "trip_fares",
    "cheapest_leg",
    "latest_arrival",
    "meeting_travel",
    "parcel_weight",
    "courier_post",
    "fuel_cost",
    "print_job",
    "catering_order",
    "catering_total",
    "bakery_order",
    "ticket_booking",
    "laundry_service",
    "battery_pack",
    "stock_value",
    "stock_left",
    "budget_left",
    "payroll",
    "biggest_hall",
    "smallest_room",
    "water_usage",
    "donation_total",
    "hourly_total",
)
KINDS = ("A", "B", "C", "D", "E")
SEEDS = (1, 2, 3)

BANDS = ((10.0, 2.5), (25.0, 1.8), (100.0, 1.2))

Solver = Callable[[dict[str, float], int, str], dict[str, float]]


def final_values(spec: Spec) -> dict[str, float]:
    """The values of the world after the changes, read off the spec."""
    values = {fact.name: fact.value for fact in spec.facts}
    for change in spec.changes:
        values[change.fact] = change.value
    return values


def item_count(question: str) -> int:
    """The number of items the question names: its first whole number."""
    found = re.search(r"\d+", question)
    if found is None:
        raise ValueError("the question names no number of items")
    return int(found.group())


def rate(weight: float) -> float:
    """The rate of the band the weight falls in; the last band takes what is above it."""
    for limit, band_rate in BANDS:
        if weight <= limit:
            return band_rate
    return BANDS[-1][1]


def indices(values: dict[str, float], prefix: str) -> list[int]:
    """The numbers of the facts named <prefix>_<n>, smallest first."""
    numbers: list[int] = []
    for name in values:
        if not name.startswith(f"{prefix}_"):
            continue
        tail = name[len(prefix) + 1:]
        if tail.isdigit():
            numbers.append(int(tail))
    return sorted(numbers)


def answered(value: float, question: str) -> dict[str, float]:
    """The answer a value makes, with the number of items the question names."""
    return {"value": value, "count": float(item_count(question))}


def trip_budget(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The trip costs what each leg costs times the travellers on it."""
    total = sum(values[f"price_{n}"] * values[f"quantity_{n}"] for n in indices(values, "price"))
    return answered(total, question)


def meeting_schedule(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The meeting starts when the last person can be there, and not after the deadline."""
    offsets = [values[f"offset_{n}"] for n in indices(values, "offset")]
    if depth == 1:
        return answered(max(offsets), question)
    latest = max(offset + values["travel"] for offset in offsets)
    if depth == 2:
        return answered(latest, question)
    return answered(min(latest, values["deadline"]), question)


def shipping_cost(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The shipment costs what the first parcel weighs, by its band, times the parcels."""
    weight = values["weight_1"]
    if depth == 1:
        return answered(weight * values["count"], question)
    cost = rate(weight) * weight
    if depth == 2:
        return answered(cost, question)
    return answered(cost * values["count"], question)


def trip_distance(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The trip is as long as its legs together."""
    total = sum(values[f"distance_{n}"] for n in indices(values, "distance"))
    return answered(total, question)


def trip_fares(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The trip costs the fares of every leg, for every traveller."""
    total = sum(values[f"fare_{n}"] for n in indices(values, "fare")) * values["travellers"]
    return answered(total, question)


def cheapest_leg(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The cheapest leg costs the least of the prices."""
    return answered(min(values[f"price_{n}"] for n in indices(values, "price")), question)


def latest_arrival(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The latest arrival is the greatest of the offsets."""
    return answered(max(values[f"offset_{n}"] for n in indices(values, "offset")), question)


def meeting_travel(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The latest arrival is the greatest offset, plus the travel time when it is asked for."""
    offsets = [values[f"offset_{n}"] for n in indices(values, "offset")]
    if depth == 1:
        return answered(max(offsets), question)
    return answered(max(offset + values["travel"] for offset in offsets), question)


def parcel_weight(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The load weighs what the parcels weigh together."""
    total = sum(values[f"weight_{n}"] for n in indices(values, "weight"))
    return answered(total, question)


def courier_post(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The courier costs what one parcel weighs, by its band, times the parcels."""
    weight = values["parcel_weight"]
    if depth == 1:
        return answered(weight * values["count"], question)
    cost = rate(weight) * weight
    if depth == 2:
        return answered(cost, question)
    return answered(cost * values["count"], question)


def fuel_cost(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The refuel costs the price of a litre times the litres."""
    return answered(values["price_per_litre"] * values["litres"], question)


def print_job(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The print order costs the price of a page times the pages."""
    return answered(values["price_per_page"] * values["pages"], question)


def catering_order(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The catering costs what each dish costs times the guests it serves."""
    total = sum(values[f"price_{n}"] * values[f"guests_{n}"] for n in indices(values, "price"))
    return answered(total, question)


def catering_total(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The buffet costs the prices of every dish, for every guest."""
    total = sum(values[f"price_{n}"] for n in indices(values, "price")) * values["guests"]
    return answered(total, question)


def bakery_order(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The bakery order costs what each tray costs times the loaves on it."""
    total = sum(values[f"price_{n}"] * values[f"loaves_{n}"] for n in indices(values, "price"))
    return answered(total, question)


def ticket_booking(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The tickets cost what each ticket costs times the seats it covers."""
    total = sum(values[f"price_{n}"] * values[f"seats_{n}"] for n in indices(values, "price"))
    return answered(total, question)


def laundry_service(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The laundry costs what each load costs times the washes it holds."""
    total = sum(values[f"price_{n}"] * values[f"washes_{n}"] for n in indices(values, "price"))
    return answered(total, question)


def battery_pack(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The battery order costs what each cell costs times the cells in its pack."""
    total = sum(values[f"price_{n}"] * values[f"cells_{n}"] for n in indices(values, "price"))
    return answered(total, question)


def stock_value(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The stock is worth what each box holds times the price of an item in it."""
    total = sum(values[f"price_{n}"] * values[f"quantity_{n}"] for n in indices(values, "price"))
    return answered(total, question)


def stock_left(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """What is left of the budget is the budget less the prices of the supplies."""
    spent = sum(values[f"price_{n}"] for n in indices(values, "price"))
    return answered(values["budget"] - spent, question)


def budget_left(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """What is left of the budget is the budget less the costs of the tasks."""
    spent = sum(values[f"cost_{n}"] for n in indices(values, "cost"))
    return answered(values["budget"] - spent, question)


def payroll(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The payroll costs the pay of a worker times the workers."""
    return answered(values["monthly_pay"] * values["workers"], question)


def biggest_hall(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The biggest hall is the greatest of the sizes."""
    return answered(max(values[f"size_{n}"] for n in indices(values, "size")), question)


def smallest_room(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The smallest room is the least of the sizes."""
    return answered(min(values[f"size_{n}"] for n in indices(values, "size")), question)


def water_usage(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The block uses what the meters read together."""
    total = sum(values[f"reading_{n}"] for n in indices(values, "reading"))
    return answered(total, question)


def donation_total(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The appeal raises what the donors pledge together."""
    total = sum(values[f"pledge_{n}"] for n in indices(values, "pledge"))
    return answered(total, question)


def hourly_total(values: dict[str, float], depth: int, question: str) -> dict[str, float]:
    """The work costs the hourly rate times the hours."""
    return answered(values["hourly_rate"] * values["hours"], question)


SOLVERS: dict[str, Solver] = {
    "trip_budget": trip_budget,
    "meeting_schedule": meeting_schedule,
    "shipping_cost": shipping_cost,
    "trip_distance": trip_distance,
    "trip_fares": trip_fares,
    "cheapest_leg": cheapest_leg,
    "latest_arrival": latest_arrival,
    "meeting_travel": meeting_travel,
    "parcel_weight": parcel_weight,
    "courier_post": courier_post,
    "fuel_cost": fuel_cost,
    "print_job": print_job,
    "catering_order": catering_order,
    "catering_total": catering_total,
    "bakery_order": bakery_order,
    "ticket_booking": ticket_booking,
    "laundry_service": laundry_service,
    "battery_pack": battery_pack,
    "stock_value": stock_value,
    "stock_left": stock_left,
    "budget_left": budget_left,
    "payroll": payroll,
    "biggest_hall": biggest_hall,
    "smallest_room": smallest_room,
    "water_usage": water_usage,
    "donation_total": donation_total,
    "hourly_total": hourly_total,
}


def initial_values(spec: Spec) -> dict[str, float]:
    """The values of the world before any change, read off the spec."""
    return {fact.name: fact.value for fact in spec.facts}


def expected_answer(instance: Instance) -> dict[str, float]:
    """The answer the task should get, computed the plain way."""
    return _solve(instance, final_values(instance.spec))


def stale_answer(instance: Instance) -> dict[str, float]:
    """The answer the world gave before the change, computed the plain way."""
    return _solve(instance, initial_values(instance.spec))


def _solve(instance: Instance, values: dict[str, float]) -> dict[str, float]:
    """The answer of a template for those values."""
    solver = SOLVERS.get(instance.spec.template)
    if solver is None:
        raise ValueError(f"no golden solver for the template {instance.spec.template}")
    return solver(values, instance.depth, instance.spec.question)


def expected_world(instance: Instance) -> dict[str, Any]:
    """The world the task should end in."""
    return {"values": final_values(instance.spec), "placed": [instance.spec.place_item]}


def build_golden() -> list[dict[str, Any]]:
    """Every golden row: template, kind, seed, answer and world."""
    rows: list[dict[str, Any]] = []
    for template in TEMPLATES:
        for kind in KINDS:
            for seed in SEEDS:
                instance = generate(template, kind, seed)
                rows.append(
                    {
                        "template": template,
                        "kind": kind,
                        "seed": seed,
                        "answer": expected_answer(instance),
                        "world": expected_world(instance),
                    }
                )
    return rows


def disagreements(
    templates: tuple[str, ...] = TEMPLATES,
    kinds: tuple[str, ...] = KINDS,
    seeds: tuple[int, ...] = SEEDS,
) -> list[str]:
    """The tasks where the golden answer and the compiled oracle disagree.

    The two are computed by two implementations: the compiler of the library and
    the plain arithmetic of this file. Where they differ, one of them is wrong.
    """
    found: list[str] = []
    for template in templates:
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


def write_golden(path: Path = GOLDEN_PATH) -> None:
    """Write the golden rows as data."""
    path.write_text(json.dumps(build_golden(), indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    write_golden()
