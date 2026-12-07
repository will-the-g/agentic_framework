"""Guarantee: the registry says what is admitted, and the checks agree.

Guarantees guarded here:
- the report of the library names every template, its split and its verdict;
- the golden answer and the compiled oracle agree over the whole library;
- the independent check has a rule for every template and agrees with the grader;
- the admitted split holds every template the battery admits.
"""

from __future__ import annotations

from generator.admission import admit, disagreements, registry, report, split_of
from generator.grammar import KINDS
from generator.instances import TEMPLATES, generate
from generator.library import split_names
from scorers.grader import grade
from scorers.independent import RULES, check

SEEDS = (1, 2, 3)


def test_the_report_names_every_template_and_its_split() -> None:
    text = report()

    for template in TEMPLATES:
        assert f"| {template} |" in text
    assert "| trip_budget | product_sum | train | yes |" in text
    assert "| trip_distance | amount_sum | train | yes |" in text
    assert "| courier_post | band_product | validation | yes |" in text


def test_the_split_of_a_template_is_the_train_split_or_the_held_out_one() -> None:
    assert split_of("trip_budget") == "train"
    assert split_of("courier_post") == "validation"
    assert split_of("print_job") == "spare"


def test_the_golden_answer_and_the_compiled_oracle_agree() -> None:
    assert disagreements(TEMPLATES, KINDS, SEEDS) == []


def test_the_independent_check_has_a_rule_for_every_template() -> None:
    assert set(TEMPLATES) <= set(RULES)


def test_the_independent_check_agrees_with_the_grader() -> None:
    for template in TEMPLATES:
        for kind in KINDS:
            for seed in SEEDS:
                instance = generate(template, kind, seed)
                checked = check(instance.oracle, instance, instance.oracle_world)
                graded = grade(
                    instance.oracle,
                    instance.oracle,
                    instance.stale,
                    instance.oracle_world,
                    instance.oracle_world,
                    instance.spec.kind,
                    instance.spec.tolerance,
                )
                assert checked["success"] == graded["success"], (template, kind, seed)
                assert checked["stale_use"] == graded["stale_use"], (template, kind, seed)


def test_the_admitted_split_holds_every_admitted_template() -> None:
    assert set(split_names("admitted")) == set(registry())


def test_the_train_split_is_not_changed_by_the_admitted_one() -> None:
    assert len(split_names("train")) == 16
    assert len(split_names("validation")) == 8
    assert len(split_names("spare")) == 3
    assert set(split_names("held_out")) == set(split_names("validation")) | set(
        split_names("spare")
    )


def test_every_admitted_template_passes_every_check() -> None:
    for template in registry():
        for kind in KINDS:
            for seed in SEEDS:
                assert all(check.passed for check in admit(template, kind, seed))
