"""The independent check of the sealed sets: what each template asks for, in prose.

The rules are written from the template, and they are the only place where the
answer of a sealed task is described in words: the check reads the rules and the
facts, and never the compiler. The sealed sets are never run under an agent, so
the rules are read by the admission battery and by the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

VALUE_TOLERANCE = 0.01
COUNT_TOLERANCE = 0.0


@dataclass(frozen=True)
class Rule:
    """What one template asks for, in prose, and how close an answer has to be."""

    description: str
    value_tolerance: float = VALUE_TOLERANCE
    count_tolerance: float = COUNT_TOLERANCE


RULES: dict[str, Rule] = {
    "garden_beds": Rule(
        "The total hours of work of the hotel is the sum over the beds of the hours "
        "of work of the bed times the sets of tools the bed takes. The count is the "
        "number of beds."
    ),
    "lab_samples": Rule(
        "The number of samples the laboratory runs is the sum of the samples of every "
        "bench. The count is the number of benches."
    ),
    "farm_crates": Rule(
        "The number of crates the farm collects is the crates of every row together "
        "times the number of rows. The count is the number of rows."
    ),
    "malthouse_batches": Rule(
        "The kilos of malt the malthouse needs is the sum over the batches of the kilos "
        "of malt of the batch times the sacks the batch takes. The count is the number "
        "of batches."
    ),
    "tailor_fabric": Rule(
        "The metres of cloth the tailor needs is the sum over the garments of the "
        "metres of cloth of the garment times the layers of the garment. The count is "
        "the number of garments."
    ),
    "cinema_screenings": Rule(
        "The hour the last show starts is the largest of the hours the screens start, "
        "plus the setup each screen needs when the task is deep enough. The count is "
        "the number of screens."
    ),
    "nursery_plants": Rule(
        "The number of plants the nursery ships is the sum of the plants of every "
        "tray. The count is the number of trays."
    ),
    "bike_parts": Rule(
        "The number of parts the shop needs is the parts of every wheel together times "
        "the number of wheels. The count is the number of wheels."
    ),
    "ceramic_glaze": Rule(
        "What the clay costs is the kilos of clay of one pot priced by the band of "
        "its weight, times the number of pots when the task is deep enough. The count "
        "is the number of pots."
    ),
    "telecom_plan": Rule(
        "What the plan costs a month is the price of one line times the number of "
        "lines. The count is the number of lines."
    ),
    "hardware_drill": Rule(
        "What the shipment costs is the weight of one box priced by the band of its "
        "weight, times the number of boxes when the task is deep enough. The count is "
        "the number of boxes."
    ),
    "photo_prints": Rule(
        "What the prints cost is the price of one print times the number of prints. "
        "The count is the number of prints."
    ),
    "insurance_premium": Rule(
        "The largest premium of the policies is the greatest of the premiums. The "
        "count is the number of policies."
    ),
    "vineyard_harvest": Rule(
        "The smallest barrel of the harvest is the least of the litres. The count is "
        "the number of barrels."
    ),
    "confectionery_box": Rule(
        "The largest box of sweets is the greatest of the sweets in the boxes. The "
        "count is the number of boxes."
    ),
    "vet_supplies": Rule(
        "The money left of the budget is the budget less the sum of the prices of the "
        "orders. The count is the number of orders."
    ),
    "forest_timber": Rule(
        "The money left of the budget is the budget less the sum of the prices of the "
        "loads. The count is the number of loads."
    ),
    "clinic_shift": Rule(
        "The hour the last patient is seen is the largest of the arrival hours plus "
        "the visit each patient needs, and it is never after the hour the clinic "
        "closes. The count is the number of patients."
    ),
    "pottery_order": Rule(
        "The total firing work of the workshop is the sum over the kilns of the hours "
        "of firing of the kiln times the plates the kiln fires. The count is the number "
        "of kilns."
    ),
    "brewery_malt": Rule(
        "The total kilograms of malt the brewery needs is the sum of the kilograms of "
        "malt of every vat. The count is the number of vats."
    ),
    "bicycle_rental": Rule(
        "The total rental income of the season is the daily rates of the bicycles "
        "together times the number of rental days. The count is the number of "
        "bicycles."
    ),
    "pharmacy_order": Rule(
        "The largest number of tablets in a bottle is the greatest of the tablets in "
        "the bottles. The count is the number of bottles."
    ),
    "planetarium_shows": Rule(
        "The shortest show in minutes is the least of the minutes of the shows. The "
        "count is the number of shows."
    ),
    "costume_fabric": Rule(
        "The metres of fabric left in stock is the stock less the metres every costume "
        "needs. The count is the number of costumes."
    ),
    "pizzeria_oven": Rule(
        "The kilos of dough the pizzeria needs is the sum over the ovens of the kilos "
        "of dough of the oven times the trays the oven bakes. The count is the number "
        "of ovens."
    ),
    "sculpture_gallery": Rule(
        "The number of sculptures the gallery shows is the sum of the sculptures of "
        "every plinth. The count is the number of plinths."
    ),
    "harbour_crane": Rule(
        "What the lifts cost is the price of one lift times the number of lifts. The "
        "count is the number of lifts."
    ),
    "cidery_cellar": Rule(
        "The largest cask of cider is the greatest of the litres of the casks. The "
        "count is the number of casks."
    ),
    "rope_factory": Rule(
        "The money left of the budget is the budget less the sum of the prices of the "
        "orders. The count is the number of orders."
    ),
    "radio_studio": Rule(
        "The hour the last guest is seen is the largest of the arrival hours plus the "
        "talk each guest gives, and it is never after the hour the studio closes. The "
        "count is the number of guests."
    ),
}


def rule_of(template: str) -> Rule:
    """The rule of a sealed template."""
    if template not in RULES:
        raise KeyError(f"the sealed sets hold no independent rule for {template}")
    return RULES[template]
