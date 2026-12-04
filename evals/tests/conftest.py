"""The fixtures of the eval tests."""

from __future__ import annotations

import pytest

from generator.grammar import KINDS, TEMPLATES
from generator.instances import Instance, generate


@pytest.fixture(scope="session")
def instances() -> list[Instance]:
    """One instance of every template and kind."""
    return [generate(template, kind, 1) for template in TEMPLATES for kind in KINDS]


@pytest.fixture(scope="session")
def one_instance() -> Instance:
    """One instance of one template and kind."""
    return generate("trip_budget", "A", 1)
