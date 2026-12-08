"""Offline: a simulation whose truth is known, to check the analysis against.

The simulation draws templates, gives every template a known effect, draws the
trials inside it and puts a known difference between the two conditions. The
truth is known, so the coverage of an interval and the bias of an estimate can
be measured.

Two things vary from template to template, and they are different things:

- the difficulty of the template, which moves both conditions together. The
  paired difference cancels it, so it says nothing about the interval.
- the size of the difference between the two conditions on that template, which
  does not cancel. This is what the clustering is about: the templates are not
  independent of each other, the instances inside one are.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Simulation:
    """The truth of a simulation and the way it draws its trials."""

    templates: int
    instances: int
    difference: float
    template_effect: float = 0.20
    within: float = 0.30

    def draw(self, seed: int) -> list[dict[str, Any]]:
        """The trials of the two conditions over the same instances.

        The two conditions are separate runs, so the noise of a trial is
        different in each of them: what the pair shares is the difficulty of the
        template, and that is what the pairing removes.
        """
        rng = random.Random(seed)
        rows: list[dict[str, Any]] = []
        for template in range(self.templates):
            difficulty = rng.gauss(0.0, self.template_effect)
            treatment = rng.gauss(0.0, self.template_effect)
            for instance in range(self.instances):
                rows.append(
                    {
                        "instance": f"{template}-{instance}",
                        "template": f"t{template}",
                        "first": self.difference / 2 + treatment + rng.gauss(0.0, self.within),
                        "second": -self.difference / 2 + difficulty + rng.gauss(0.0, self.within),
                    }
                )
        return rows


def rows_of(drawn: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    """The rows of one condition, in the shape the analysis reads.

    The instance keeps the same name in the two conditions: the pair of an
    instance is what the paired difference is made of.
    """
    return [
        {
            "instance": str(row["instance"]),
            "template": row["template"],
            "success": row[condition],
        }
        for row in drawn
    ]


def coverage_of(
    estimator: Callable[..., Any],
    runs: int,
    templates: int,
    instances: int,
    difference: float,
    **kwargs: Any,
) -> float:
    """The share of the runs whose interval of the estimate holds the truth."""
    simulation = Simulation(templates=templates, instances=instances, difference=difference)
    covered = 0
    for run in range(runs):
        drawn = simulation.draw(run)
        result = estimator(
            rows_of(drawn, "first"), rows_of(drawn, "second"), **kwargs
        )
        if result.low <= difference <= result.high:
            covered += 1
    return covered / runs


def bias_of(
    estimator: Callable[..., Any],
    runs: int,
    templates: int,
    instances: int,
    difference: float,
    **kwargs: Any,
) -> float:
    """The bias of the estimate of the paired difference, over the runs."""
    simulation = Simulation(templates=templates, instances=instances, difference=difference)
    estimates = []
    for run in range(runs):
        drawn = simulation.draw(run)
        result = estimator(
            rows_of(drawn, "first"), rows_of(drawn, "second"), **kwargs
        )
        estimates.append(float(result.mean))
    return sum(estimates) / len(estimates) - difference
