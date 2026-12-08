"""The statistics: paired differences between two conditions, and pass^k.

The trials of an instance are averaged first, so every instance counts once. The
instances are then grouped by template, and the standard error of the mean
difference is clustered by that group: the templates are not independent of each
other, the instances inside one are.

The estimator is the cluster-robust one. The templates are the units that are
independent of each other, so the variance of the mean of the differences is the
spread of the template means over the number of templates:

    variance = sum over templates of (mean of the template - mean) squared
               over the number of templates

The earlier estimator divided that spread by the number of instances instead,
which made the standard error grow with the square root of the number of
templates: over sixteen templates it was four times too large, and every
interval of the study was four times too wide.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import comb, sqrt
from typing import Any

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Difference:
    """The difference between two conditions, over the same instances."""

    metric: str
    mean: float
    stderr: float
    low: float
    high: float
    instances: int
    templates: int

    def as_dict(self) -> dict[str, Any]:
        """The difference as plain data."""
        return {
            "metric": self.metric,
            "mean": self.mean,
            "stderr": self.stderr,
            "low": self.low,
            "high": self.high,
            "instances": self.instances,
            "templates": self.templates,
        }


def paired_difference(
    rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], metric: str = "success"
) -> Difference:
    """The mean difference between two conditions, with a clustered standard error."""
    means_a = _instance_means(rows_a, metric)
    means_b = _instance_means(rows_b, metric)
    pairs = [
        (means_a[key][0], means_b[key][0], means_a[key][1])
        for key in sorted(set(means_a) & set(means_b))
    ]
    if not pairs:
        return Difference(metric, 0.0, 0.0, 0.0, 0.0, 0, 0)
    differences = [first - second for first, second, _ in pairs]
    mean = sum(differences) / len(differences)
    stderr = _clustered_stderr(pairs, mean)
    templates = len({template for _, _, template in pairs})
    return Difference(
        metric=metric,
        mean=mean,
        stderr=stderr,
        low=mean - Z_95 * stderr,
        high=mean + Z_95 * stderr,
        instances=len(differences),
        templates=templates,
    )


def _instance_means(rows: list[dict[str, Any]], metric: str) -> dict[str, tuple[float, str]]:
    """The mean of an instance (its trials averaged first) and the template it is in."""
    totals: dict[str, list[float]] = {}
    templates: dict[str, str] = {}
    for row in rows:
        key = str(row.get("instance", ""))
        totals.setdefault(key, []).append(float(row.get(metric, 0.0)))
        templates[key] = str(row.get("template", ""))
    return {
        key: (sum(values) / len(values), templates[key]) for key, values in totals.items()
    }


def _clustered_stderr(pairs: list[tuple[float, float, str]], mean: float) -> float:
    """The standard error of the mean difference, clustered by template.

    The templates are the units that are independent of each other, so the
    variance of the mean is the variance of the sum of the cluster totals over
    the number of instances, squared:

        variance = correction * sum over templates of (total of the template
                   - expected total) squared, over the number of instances squared

    The correction is the usual one for a small number of clusters.

    The earlier estimator divided the spread of the template means by the number
    of instances, which made the standard error grow with the square root of the
    number of templates: over sixteen templates it was four times too large, and
    every interval of the study was four times too wide.
    """
    clusters: dict[str, list[float]] = {}
    for first, second, template in pairs:
        clusters.setdefault(template, []).append(first - second)
    count = len(clusters)
    total = len(pairs)
    if count < 2 or total < 2:
        return 0.0
    meat = 0.0
    for values in clusters.values():
        total_of_cluster = sum(values)
        expected = len(values) * mean
        meat += (total_of_cluster - expected) ** 2
    correction = (count / (count - 1)) * ((total - 1) / (total - count))
    return sqrt(correction * meat / (total**2))


def bootstrap_difference(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric: str = "success",
    draws: int = 2000,
    seed: int = 20261208,
) -> Difference:
    """The paired difference, with the interval of the cluster bootstrap.

    The templates are drawn with replacement, and the instances inside a drawn
    template come with it: the templates are the units that are independent of
    each other, so the bootstrap draws them and not the instances.
    """
    means_a = _instance_means(rows_a, metric)
    means_b = _instance_means(rows_b, metric)
    clusters: dict[str, list[float]] = {}
    for key in sorted(set(means_a) & set(means_b)):
        first, template = means_a[key]
        second, _ = means_b[key]
        clusters.setdefault(template, []).append(first - second)
    if not clusters:
        return Difference(metric, 0.0, 0.0, 0.0, 0.0, 0, 0)
    names = sorted(clusters)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(draws):
        picked = [clusters[names[rng.randrange(len(names))]] for _ in names]
        values = [value for group in picked for value in group]
        means.append(sum(values) / len(values))
    means.sort()
    low = means[int(0.025 * len(means))]
    high = means[min(len(means) - 1, int(0.975 * len(means)))]
    mean = sum(sum(values) for values in clusters.values()) / sum(
        len(values) for values in clusters.values()
    )
    stderr = sqrt(sum((value - mean) ** 2 for value in means) / (len(means) - 1))
    return Difference(
        metric, mean, stderr, low, high, len(means), len(clusters)
    )


def pass_k(correct: int, total: int, k: int) -> float:
    """The unbiased estimator of pass^k: the chance that k trials all pass.

    It is the probability that k of the total trials are right, given that
    `correct` of them are.
    """
    if total <= 0 or k <= 0 or k > total:
        return 0.0
    if correct < k:
        return 0.0
    return comb(correct, k) / comb(total, k)


def pass_k_of(rows: list[dict[str, Any]], k: int, metric: str = "success") -> float:
    """The pass^k of a set of trials, averaged over the instances."""
    totals: dict[str, list[float]] = {}
    for row in rows:
        totals.setdefault(str(row.get("instance", "")), []).append(float(row.get(metric, 0.0)))
    if not totals:
        return 0.0
    values = [
        pass_k(int(round(sum(per_instance))), len(per_instance), k)
        for per_instance in totals.values()
    ]
    return sum(values) / len(values)
