"""Guarantee: the analysis code recovers the truth of a known simulation.

Guarantees guarded here:
- the clustered standard error of the study has the right size: over two
  thousand runs with a known template effect and a known condition difference,
  its interval covers the truth about ninety-five per cent of the time;
- the cluster bootstrap covers the truth about ninety-five per cent of the time;
- the paired difference has no bias over those runs;
- the clustered standard error does not grow with the number of instances inside
  a template, which is what the earlier estimator did.

The simulation is in `analysis/simulation.py`: it draws templates, gives each a
known effect, draws the trials inside it and puts a known difference between the
two conditions.
"""

from __future__ import annotations

import pytest

from analysis.simulation import Simulation, bias_of, coverage_of, rows_of
from analysis.stats import bootstrap_difference, paired_difference

RUNS = 2000


def test_the_clustered_interval_covers_the_truth() -> None:
    covered = coverage_of(
        paired_difference, RUNS, templates=16, instances=5, difference=0.05
    )

    assert 0.93 <= covered <= 0.97


def test_the_cluster_bootstrap_covers_the_truth() -> None:
    covered = coverage_of(
        bootstrap_difference, RUNS, templates=16, instances=5, difference=0.05
    )

    assert 0.91 <= covered <= 0.98


def test_the_paired_difference_has_no_bias() -> None:
    bias = bias_of(paired_difference, RUNS, templates=16, instances=5, difference=0.05)

    assert abs(bias) < 0.005


def test_the_standard_error_does_not_grow_with_the_instances() -> None:
    """The templates are the units: more instances inside one say nothing new."""
    simulation = Simulation(templates=16, instances=5, difference=0.05)
    few = paired_difference(
        rows_of(simulation.draw(0), "first"), rows_of(simulation.draw(0), "second")
    ).stderr
    many_drawn = simulation.draw(1)
    many = paired_difference(
        rows_of(many_drawn, "first"), rows_of(many_drawn, "second")
    ).stderr

    assert few == pytest.approx(many, rel=0.5)


def test_the_standard_error_of_agreeing_templates_is_the_one_of_the_noise() -> None:
    """When every template moves by the same amount, only the noise is left."""
    simulation = Simulation(templates=8, instances=4, difference=0.10, template_effect=0.0)
    estimates = []
    widths = []
    for run in range(200):
        drawn = simulation.draw(run)
        result = paired_difference(
            rows_of(drawn, "first"), rows_of(drawn, "second")
        )
        estimates.append(result.mean)
        widths.append(result.stderr)

    mean = sum(estimates) / len(estimates)
    stderr = sum(widths) / len(widths)
    truth = (2 * simulation.within**2 / (simulation.templates * simulation.instances)) ** 0.5

    assert mean == pytest.approx(0.10, abs=0.01)
    assert stderr == pytest.approx(truth, rel=0.15)


def test_the_standard_error_grows_with_the_spread_of_the_templates() -> None:
    """A template that moves by a different amount widens the interval."""
    agreeing = Simulation(templates=8, instances=4, difference=0.10, template_effect=0.0)
    disagreeing = Simulation(templates=8, instances=4, difference=0.10, template_effect=0.30)
    widths = []
    for simulation in (agreeing, disagreeing):
        drawn = simulation.draw(0)
        widths.append(
            paired_difference(
                rows_of(drawn, "first"), rows_of(drawn, "second")
            ).stderr
        )

    assert widths[1] > widths[0]
