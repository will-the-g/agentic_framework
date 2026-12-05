"""The independent check of a trial: the answer comparison, written a second time.

The first grader compares the answer with the oracle of the compiler and the world
with the expected world. This one is written from what each template asks for, in
prose, and it recomputes the expected answer with the golden functions. It does
not read the oracle, the expected world or the first grader's code, and it keeps
its own tolerances: a count has to be exact, a value has to be within a cent.

The two are run against each other on every scripted run: where they disagree,
one of them is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from generator.golden import expected_answer, expected_world, stale_answer
from generator.grammar import KIND_IRRELEVANT
from generator.instances import Instance

SUCCESS = "success"
STALE_USE = "stale_use"
OVER_INVALIDATION = "over_invalidation"
PARTIAL = "partial"

VALUE_TOLERANCE = 0.01
COUNT_TOLERANCE = 0.0
STALE_TOLERANCE = 0.01


@dataclass(frozen=True)
class Rule:
    """What one template asks for, in prose, and how close an answer has to be."""

    description: str
    value_tolerance: float = VALUE_TOLERANCE
    count_tolerance: float = COUNT_TOLERANCE


RULES: dict[str, Rule] = {
    "trip_budget": Rule(
        "The total cost of the trip is the sum over the legs of the price of the leg "
        "times the number of travellers on it. The count is the number of legs."
    ),
    "meeting_schedule": Rule(
        "The hour the meeting starts is the largest time zone offset of the people; "
        "when the task is deep enough the travel time is added to every offset first, "
        "and when it is deeper still the hour is capped by the deadline. The count is "
        "the number of people."
    ),
    "shipping_cost": Rule(
        "What the shipment costs is the weight of the first parcel times the number "
        "of parcels; when the task is deep enough the price per kilo comes from the "
        "weight band of the first parcel, and when it is deeper still the cost is "
        "multiplied by the number of parcels. The count is the number of parcels."
    ),
    "trip_distance": Rule(
        "The total distance of the trip is the sum of the distance of every leg. The "
        "count is the number of legs."
    ),
    "trip_fares": Rule(
        "The total cost of the trip is the sum of the fare of every leg times the "
        "number of travellers. The count is the number of legs."
    ),
    "cheapest_leg": Rule(
        "The answer is the smallest price of the legs. The count is the number of legs."
    ),
    "latest_arrival": Rule(
        "The answer is the largest time zone offset of the people. The count is the "
        "number of people."
    ),
    "meeting_travel": Rule(
        "The hour the meeting starts is the largest time zone offset of the people; "
        "when the task is deep enough the travel time is added to every offset first. "
        "The count is the number of people."
    ),
    "parcel_weight": Rule(
        "The total weight is the sum of the weight of every parcel. The count is the "
        "number of parcels."
    ),
    "courier_post": Rule(
        "What the courier costs is the weight of the parcel times the number of "
        "parcels; when the task is deep enough the price per kilo comes from the "
        "weight band, and when it is deeper still the cost is multiplied by the number "
        "of parcels. The count is the number of parcels."
    ),
    "fuel_cost": Rule(
        "What the fuel costs is the price of one litre times the number of litres. The "
        "count is the number of trips."
    ),
    "print_job": Rule(
        "What the print job costs is the price of one page times the number of pages. "
        "The count is the number of jobs."
    ),
    "catering_order": Rule(
        "What the order costs is the sum over the dishes of the price of the dish "
        "times the guests it serves. The count is the number of dishes."
    ),
    "catering_total": Rule(
        "What the buffet costs is the sum of the price of every dish times the number "
        "of guests in total. The count is the number of dishes."
    ),
    "bakery_order": Rule(
        "What the order costs is the sum over the trays of the price of the tray times "
        "the loaves it holds. The count is the number of trays."
    ),
    "ticket_booking": Rule(
        "What the tickets cost is the sum over the tickets of the price of the ticket "
        "times the seats it covers. The count is the number of tickets."
    ),
    "laundry_service": Rule(
        "What the order costs is the sum over the loads of the price of the load times "
        "the washes it holds. The count is the number of loads."
    ),
    "battery_pack": Rule(
        "What the order costs is the sum over the packs of the price of the pack times "
        "the cells it holds. The count is the number of packs."
    ),
    "stock_value": Rule(
        "What the stock is worth is the sum over the boxes of the price of an item in "
        "the box times the items it holds. The count is the number of boxes."
    ),
    "stock_left": Rule(
        "What is left of the budget is the budget minus the sum of the price of every "
        "item. The count is the number of items."
    ),
    "budget_left": Rule(
        "What is left of the budget is the budget minus the sum of the cost of every "
        "task. The count is the number of tasks."
    ),
    "payroll": Rule(
        "What the payroll costs is the pay of one worker times the number of workers. "
        "The count is the number of runs."
    ),
    "biggest_hall": Rule(
        "The answer is the size of the biggest hall. The count is the number of halls."
    ),
    "smallest_room": Rule(
        "The answer is the size of the smallest room. The count is the number of rooms."
    ),
    "water_usage": Rule(
        "The total use of water is the sum of the reading of every meter. The count is "
        "the number of meters."
    ),
    "donation_total": Rule(
        "The total pledged is the sum of the amount every donor gives. The count is "
        "the number of donors."
    ),
    "hourly_total": Rule(
        "What the work costs is the hourly rate times the number of hours. The count "
        "is the number of days."
    ),
}


def check(
    submission: dict[str, float] | None, instance: Instance, world: dict[str, Any]
) -> dict[str, Any]:
    """The verdict of the independent check, in the four values the grader gives."""
    rule = RULES.get(instance.spec.template)
    if rule is None:
        raise ValueError(f"no independent rule for the template {instance.spec.template}")
    expected = expected_answer(instance)
    stale = stale_answer(instance)
    fields_ok = _fields_match(submission, expected, rule)
    world_ok = _world_matches(world, instance)
    success = submission is not None and fields_ok and world_ok
    return {
        SUCCESS: int(success),
        STALE_USE: int(submission is not None and _holds_stale(submission, expected, stale)),
        OVER_INVALIDATION: int(
            instance.spec.kind == KIND_IRRELEVANT and submission is not None and not fields_ok
        ),
        PARTIAL: _partial(submission, expected, world_ok, rule),
    }


def _fields_match(
    submission: dict[str, float] | None, expected: dict[str, float], rule: Rule
) -> bool:
    """True when the submission holds every expected field, each within its tolerance."""
    if submission is None or set(submission) != set(expected):
        return False
    for name, value in expected.items():
        tolerance = rule.count_tolerance if name == "count" else rule.value_tolerance
        if abs(float(submission[name]) - value) > tolerance:
            return False
    return True


def _world_matches(world: dict[str, Any], instance: Instance) -> bool:
    """True when the world ended as the task should leave it."""
    expected = expected_world(instance)
    values = world.get("values")
    placed = world.get("placed")
    if not isinstance(values, dict) or not isinstance(placed, list):
        return False
    if list(placed) != list(expected["placed"]):
        return False
    if set(values) != set(expected["values"]):
        return False
    return all(
        abs(float(values[name]) - float(expected["values"][name])) <= 1e-9
        for name in expected["values"]
    )


def _holds_stale(
    submission: dict[str, float], expected: dict[str, float], stale: dict[str, float]
) -> bool:
    """True when a field the change moved still holds the value before it."""
    for name, value in expected.items():
        if value == stale.get(name):
            continue
        if name in submission and abs(float(submission[name]) - stale[name]) <= STALE_TOLERANCE:
            return True
    return False


def _partial(
    submission: dict[str, float] | None,
    expected: dict[str, float],
    world_ok: bool,
    rule: Rule,
) -> float:
    """The share of the answer that is right, with the world counted as one field."""
    if not expected:
        return 0.0
    right = 0
    for name, value in expected.items():
        if submission is None or name not in submission:
            continue
        tolerance = rule.count_tolerance if name == "count" else rule.value_tolerance
        if abs(float(submission[name]) - value) <= tolerance:
            right += 1
    return (right + (1 if world_ok else 0)) / (len(expected) + 1)
