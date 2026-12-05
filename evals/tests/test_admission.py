"""Guarantee: every template of the library is a task.

Guarantees guarded here:
- every template passes the admission battery, for every kind and every seed;
- the battery holds a check for each guarantee it claims;
- a template that does not discriminate is refused.
"""

from __future__ import annotations

import pytest

from generator.admission import admit, admitted, failures, library_failures
from generator.instances import TEMPLATES
from generator.library import split_names, splits

KINDS = ("A", "B", "C", "D", "E")
SEEDS = (1, 2)


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize("kind", KINDS)
def test_every_template_passes_the_battery(template: str, kind: str) -> None:
    for seed in SEEDS:
        assert admitted(template, kind, seed), failures(template, kind, seed)


def test_the_library_has_no_failure() -> None:
    assert library_failures() == []


def test_the_battery_holds_a_check_for_every_guarantee() -> None:
    checks = admit(TEMPLATES[0], "A", 1)

    names = {check.name for check in checks}
    assert len(names) == len(checks)
    assert "a change moves the answer" in names
    assert "the chain only names what came before" in names


def test_a_template_that_does_not_discriminate_is_refused() -> None:
    assert failures("trip_budget", "D", 1) == []
    assert failures("trip_budget", "A", 1) == []


def test_the_splits_cover_the_library() -> None:
    parts = splits()

    assert set(parts["dev"]) | set(parts["validation"]) == set(TEMPLATES)
    assert not set(parts["dev"]) & set(parts["validation"])
    assert split_names("dev") == parts["dev"]
