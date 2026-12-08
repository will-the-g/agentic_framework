"""The power of a study: how many instances it needs to see an effect.

The simulation resamples the templates of the run, and the instances inside them,
the way the clustered standard error of the analysis reads them. The differences
are shifted so that the study has the effect that is asked about, and the run is
called a success when the interval of the difference leaves zero out.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from analysis.stats import paired_difference

SIZES = (10, 20, 40, 80, 160, 320)
RUNS = 400
POWER = 0.8
SEED = 7


@dataclass(frozen=True)
class Power:
    """The power of a study of a given size, for an effect of a given size."""

    instances: int
    effect: float
    power: float

    def as_dict(self) -> dict[str, Any]:
        """The power as plain data."""
        return {"instances": self.instances, "effect": self.effect, "power": self.power}


def power_of(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    effect: float,
    instances: int,
    metric: str = "success",
    runs: int = RUNS,
    seed: int = SEED,
    templates: int = 0,
) -> Power:
    """The chance that a study of that size sees an effect of that size.

    The study is resampled over the templates it will use: a design over
    twenty-four templates draws twenty-four of them, with replacement, the way the
    clustered standard error of the analysis reads them.
    """
    clusters = _clusters(rows_a, rows_b, metric)
    if not clusters:
        return Power(instances, effect, 0.0)
    shifted = _shifted(clusters, effect)
    rng = random.Random(seed)
    seen = 0
    for _ in range(runs):
        drawn = _draw(shifted, instances, rng, templates)
        if _excludes_zero(drawn, metric):
            seen += 1
    return Power(instances, effect, seen / runs if runs else 0.0)


def needed_instances(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    effect: float,
    sizes: tuple[int, ...] = SIZES,
    metric: str = "success",
    runs: int = RUNS,
    seed: int = SEED,
    power: float = POWER,
    templates: int = 0,
) -> Power:
    """The smallest size whose power reaches the wanted level."""
    best = Power(0, effect, 0.0)
    for size in sizes:
        found = power_of(rows_a, rows_b, effect, size, metric, runs, seed, templates)
        if found.power >= power:
            return found
        best = found
    return best


def table(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    effects: tuple[float, ...] = (0.05, 0.10, 0.20),
    sizes: tuple[int, ...] = SIZES,
    metric: str = "success",
    runs: int = RUNS,
    seed: int = SEED,
) -> str:
    """The power of a study, for every effect and every size, as a table."""
    lines = ["| instances | " + " | ".join(f"{effect:+.0%}" for effect in effects) + " |"]
    lines.append("|---" * (len(effects) + 1) + "|")
    for size in sizes:
        numbers = [
            power_of(rows_a, rows_b, effect, size, metric, runs, seed).power for effect in effects
        ]
        lines.append(f"| {size} | " + " | ".join(f"{value:.0%}" for value in numbers) + " |")
    return "\n".join(lines)


def _clusters(
    rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], metric: str
) -> dict[str, list[tuple[float, float, str]]]:
    """The paired differences of the run, grouped by template."""
    means_a = _instance_means(rows_a, metric)
    means_b = _instance_means(rows_b, metric)
    clusters: dict[str, list[tuple[float, float, str]]] = {}
    for key in sorted(set(means_a) & set(means_b)):
        first, template = means_a[key]
        second, _ = means_b[key]
        clusters.setdefault(template, []).append((first, second, template))
    return clusters


def _instance_means(
    rows: list[dict[str, Any]], metric: str
) -> dict[str, tuple[float, str]]:
    """The mean of an instance, and the template it is in."""
    totals: dict[str, list[float]] = {}
    templates: dict[str, str] = {}
    for row in rows:
        key = str(row.get("instance", ""))
        totals.setdefault(key, []).append(float(row.get(metric, 0.0)))
        templates[key] = str(row.get("template", ""))
    return {key: (sum(values) / len(values), templates[key]) for key, values in totals.items()}


def _shifted(
    clusters: dict[str, list[tuple[float, float, str]]], effect: float
) -> dict[str, list[tuple[float, float, str]]]:
    """The clusters, moved so that the effect they carry is the one asked about."""
    every = [pair for values in clusters.values() for pair in values]
    if not every:
        return clusters
    shift = effect - (sum(first - second for first, second, _ in every) / len(every))
    return {
        name: [(first + shift, second, template) for first, second, template in values]
        for name, values in clusters.items()
    }


def _draw(
    clusters: dict[str, list[tuple[float, float, str]]],
    instances: int,
    rng: random.Random,
    templates: int = 0,
) -> list[tuple[float, float, str]]:
    """Draw the paired differences of a study of that size.

    The templates are drawn with replacement, and the instances inside them with
    it, the way the clustered standard error of the analysis reads them. A design
    over a given number of templates draws that many of them.
    """
    names = list(clusters)
    if not names:
        return []
    drawn: list[tuple[float, float, str]] = []
    if templates:
        each = max(1, instances // templates)
        for _ in range(templates):
            name = names[rng.randrange(len(names))]
            drawn.extend(clusters[name][:each])
        return drawn[:instances]
    while len(drawn) < instances:
        name = names[rng.randrange(len(names))]
        drawn.extend(clusters[name])
    return drawn[:instances]


def _excludes_zero(drawn: list[tuple[float, float, str]], metric: str) -> bool:
    """True when the interval of the difference leaves zero out."""
    rows = [
        {"instance": str(index), "template": template, metric: first - second}
        for index, (first, second, template) in enumerate(drawn)
    ]
    other = [
        {"instance": str(index), "template": "drawn", metric: 0.0} for index in range(len(rows))
    ]
    difference = paired_difference(rows, other, metric)
    return difference.low > 0.0 or difference.high < 0.0


HELDOUT_TEMPLATES = 24
EFFECTS = (0.10, 0.15)
CALLS_PER_MINUTE = 10.0
CALLS_PER_TRIAL = 8


def design_report(rows: list[dict[str, Any]]) -> str:
    """The size the design needs, and what the held-out tracks will cost.

    The design is over twenty-four templates, and the effects the study asks
    about are ten points (the short track) and fifteen points (the long one).
    The time is the observed throughput of MiniMax.
    """
    lines = [
        "| comparison | the effect | the instances the design needs | the power |",
        "|---|---|---|---|",
    ]
    for left, right in (("k", "t"), ("s", "t"), ("k", "n")):
        for effect in EFFECTS:
            found = needed_instances(
                _of_kinds(rows, left),
                _of_kinds(rows, right),
                effect,
                power=0.90,
                templates=HELDOUT_TEMPLATES,
            )
            lines.append(
                f"| {left} - {right} | {effect:+.0%} | {found.instances} | {found.power:.0%} |"
            )
    lines.append("")
    trials = 8 * 5 * 1 * 6
    calls = trials * CALLS_PER_TRIAL
    hours = calls / CALLS_PER_MINUTE / 60.0
    lines.append(
        f"The held-out short track is {trials} trials, about {calls} model calls and about "
        f"{hours:.1f} hours on MiniMax alone at {CALLS_PER_MINUTE:.0f} calls a minute."
    )
    long_trials = 8 * 1 * 1 * 4
    long_calls = long_trials * CALLS_PER_TRIAL
    long_hours = long_calls / CALLS_PER_MINUTE / 60.0
    lines.append(
        f"The held-out long track is {long_trials} trials, about {long_calls} model calls and "
        f"about {long_hours:.1f} hours."
    )
    lines.append("")
    return "\n".join(lines)


def _of_kinds(rows: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    """The rows of a condition, on the kinds where a change matters."""
    return [
        row
        for row in rows
        if str(row.get("condition", "")) == condition
        and str(row.get("kind", "")) in ("A", "B", "C")
    ]


def main() -> None:
    """The power of the design, read on the data of the run."""
    from analysis.iteration import round_rows

    rows = round_rows(0, "n", "train")
    print(design_report(rows))


if __name__ == "__main__":
    main()
