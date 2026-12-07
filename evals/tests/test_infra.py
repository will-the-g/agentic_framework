"""Guarantee: the trials the provider cut short are told apart from the agent's.

Guarantees guarded here:
- a call that never answered is provider wait, and its wait is the wait of the
  trial;
- a trial a guard cut whose wall time was mostly provider wait is an
  infrastructure error, and every other trial a guard cut is an agent failure;
- the analysis leaves the infrastructure errors out and says how many there were.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from analysis import infra
from analysis.exporter import rows_from_log


def _event(start: float, working: float | None) -> Any:
    """A model call of a trial: when it started, and how long it took."""
    return SimpleNamespace(
        event="model",
        working_start=start,
        working_time=working,
        output=SimpleNamespace(usage=None),
    )


def _sample(events: list[Any], wall_time: float, guard: str = "time") -> Any:
    """A trial of a log, with the calls it made."""
    limit = SimpleNamespace(type=guard) if guard else None
    return SimpleNamespace(
        id="trip_budget-A-n-abcdef01",
        epoch=1,
        metadata={"hash": "abcdef01", "template": "trip_budget", "kind": "A", "condition": "n"},
        store={},
        scores={},
        events=events,
        total_time=wall_time,
        limit=limit,
        output=None,
    )


def _log(samples: list[Any]) -> Any:
    """A log that holds the given trials."""
    return SimpleNamespace(samples=samples, eval=SimpleNamespace(model="test/model"))


def test_a_call_that_never_answered_is_provider_wait() -> None:
    calls = [infra.Call(0.0, 2.0, True, True), infra.Call(2.0, 900.0, False, False)]

    wait = infra.provider_wait(calls, infra.stall_seconds())

    assert wait == 898.0


def test_the_calls_that_waited_at_once_are_counted_once() -> None:
    calls = [infra.Call(10.0, 900.0, False, False), infra.Call(10.0, 900.0, False, False)]

    wait = infra.provider_wait(calls, infra.stall_seconds())

    assert wait == 890.0


def test_a_call_that_answered_slowly_is_not_a_stall() -> None:
    """The model wrote a lot, and that is the agent's doing."""
    calls = [infra.Call(0.0, 900.0, True, True)]

    assert infra.provider_wait(calls, infra.stall_seconds()) == 0.0
    assert not infra.is_stall(calls[0], infra.stall_seconds())


def test_a_trial_the_provider_cut_is_an_infrastructure_error() -> None:
    sample = _sample([_event(0.0, 1.0), _event(1.0, None)], 900.0)

    row = rows_from_log(_log([sample]))[0]

    assert row["hit_guard"] == "time"
    assert row["stalled"]
    assert row["outcome"] == "infrastructure_error"


def test_a_trial_the_agent_blew_up_stays_a_failure() -> None:
    calls = [_event(0.0, 1.0), _event(1.0, 2.0), _event(2.0, 2.5)]
    sample = _sample(calls, 4.5, guard="token")

    row = rows_from_log(_log([sample]))[0]

    assert row["hit_guard"] == "token"
    assert row["outcome"] == "failure"


def test_a_trial_that_was_not_cut_is_never_an_infrastructure_error() -> None:
    sample = _sample([_event(0.0, None)], 900.0, guard="")

    row = rows_from_log(_log([sample]))[0]

    assert row["outcome"] == "failure"


def test_the_row_carries_the_latency_of_every_call() -> None:
    sample = _sample([_event(0.0, 1.5), _event(1.5, 2.0)], 3.5)

    row = rows_from_log(_log([sample]))[0]

    assert row["latencies"] == [1.5, 2.0]
    assert row["provider_wait"] == 0.0


def test_the_analysis_leaves_the_infrastructure_errors_out() -> None:
    rows = [
        {"outcome": "success", "success": 1},
        {"outcome": "infrastructure_error", "success": 0},
    ]

    counted = infra.counted(rows)

    assert [row["outcome"] for row in counted] == ["success"]
    assert infra.share(rows) == 0.5
    assert "1 of 2 trial(s)" in infra.note(rows)


def test_the_settings_of_the_rule_can_be_changed() -> None:
    assert infra.stall_seconds() == infra.STALL_SECONDS
    assert infra.stall_share() == infra.STALL_SHARE
    assert infra.max_attempts() == infra.MAX_ATTEMPTS
