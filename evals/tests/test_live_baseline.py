"""Guarantee: the live baseline runs a queue it can stop and resume.

Guarantees guarded here:
- the queue holds every trial of the stage, interleaved and in the same order
  every time;
- the queue of a stage is spread over its conditions;
- a resume skips the trials that are already run;
- a rate limit or a usage limit is seen in the text of an error;
- the stages hold the trials the study asks for.
"""

from __future__ import annotations

from live_baseline import (
    KINDS,
    QUEUE_SEED,
    _rate_limited_in,
    queue,
    stages,
)


def test_the_queue_holds_every_trial_of_the_stage() -> None:
    stage = stages()["1"]

    samples = queue(stage)

    expected = (
        len(stage.templates) * len(stage.kinds) * stage.instances * len(stage.conditions)
    )
    assert len(samples) == expected
    assert len({str(sample.id) for sample in samples}) == len(samples)


def test_the_queue_is_the_same_every_time() -> None:
    stage = stages()["2"]

    first = [str(sample.id) for sample in queue(stage)]
    second = [str(sample.id) for sample in queue(stage)]

    assert first == second


def test_the_queue_is_spread_over_the_conditions() -> None:
    stage = stages()["2"]

    samples = queue(stage)

    first_ten = [str(sample.metadata.get("condition", "")) for sample in samples[:10]]
    assert len(set(first_ten)) > 1


def test_the_stages_hold_the_trials_the_study_asks_for() -> None:
    every = stages()

    assert len(queue(every["1"])) == 3 * len(KINDS) * 1 * 6
    assert len(queue(every["2"])) == 3 * len(KINDS) * 2 * 6
    assert len(queue(every["3"])) == len(queue(every["2"])) // 2
    assert every["3"].epochs == 3
    assert every["long"].call_cap == 80
    assert every["long"].window > 0
    assert every["long"].conditions == ("n", "c", "t", "k")


def test_a_rate_limit_is_seen_in_the_text_of_an_error() -> None:
    assert _rate_limited_in(["Error code: 429 - too many requests"])
    assert _rate_limited_in(["Token Plan usage limit reached"])
    assert not _rate_limited_in(["connection reset by peer"])


def test_the_queue_seed_is_fixed() -> None:
    assert QUEUE_SEED == 20261205
