"""Guarantee: the runner can run the trials the provider cut short again.

Guarantees guarded here:
- a trial that a scripted agent never answered is an infrastructure error;
- the rerun queues exactly those trials, under the same trial id, with the
  attempt number they get;
- the earlier attempt stays in the log, and a trial is run at most three times.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import live_baseline
import tasks.tasks as tasks_module
from tasks.agents import oracle_agent
from tasks.tasks import instance_of

GUARD_SECONDS = 2
STALL = 30


def _study(tokens: int = 250000) -> dict[str, Any]:
    """The settings of a study whose guard cuts a stalled trial quickly."""
    return {
        "study": {
            "limits": {
                "message_limit": 25,
                "runaway_guard_tokens": tokens,
                "runaway_guard_seconds": GUARD_SECONDS,
            }
        }
    }


@pytest.fixture
def stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> live_baseline.Stage:
    """A stage of one trial, with its logs and its lock in a temporary place."""
    monkeypatch.setattr(live_baseline, "LOGS", tmp_path)
    monkeypatch.setattr(live_baseline, "LOCK", tmp_path / ".live.lock")
    monkeypatch.setattr(tasks_module, "load_study", _study)
    monkeypatch.setenv("STATEKERNEL_INFRA_STALL_SECONDS", "1")
    return live_baseline.Stage("infra", ("trip_budget",), ("A",), 1, 1, ("n",))


def _stalling(stage: live_baseline.Stage) -> Any:
    """A scripted agent that never answers in time."""
    samples = live_baseline.queue(stage)
    return oracle_agent([instance_of(sample) for sample in samples], delay=STALL)


def test_a_trial_the_provider_cut_is_an_infrastructure_error(
    stage: live_baseline.Stage,
) -> None:
    live_baseline.run_stage(stage, model=_stalling(stage))

    rows = live_baseline._rows(stage.log_path)

    assert len(rows) == 1
    assert rows[0]["hit_guard"] == "time"
    assert rows[0]["outcome"] == "infrastructure_error"


def test_the_rerun_queues_the_infrastructure_errors_again(
    stage: live_baseline.Stage,
) -> None:
    live_baseline.run_stage(stage, model=_stalling(stage))
    samples = live_baseline.queue(stage)

    retries = live_baseline._infra_retries(stage, samples)

    assert [str(sample.id) for sample in retries] == [str(samples[0].id)]
    assert dict(retries[0].metadata or {})["attempt"] == 2


def test_the_earlier_attempt_stays_in_the_log(stage: live_baseline.Stage) -> None:
    live_baseline.run_stage(stage, model=_stalling(stage))

    live_baseline.run_stage(stage, model=_stalling(stage), rerun_infra=True)

    attempts = live_baseline._attempts(stage.log_path)
    assert attempts == {str(live_baseline.queue(stage)[0].id): 2}
    rows = live_baseline._rows(stage.log_path)
    assert len(rows) == 2
    assert sorted(int(row["attempt"]) for row in rows) == [1, 2]


def test_a_trial_is_run_at_most_three_times(stage: live_baseline.Stage) -> None:
    live_baseline.run_stage(stage, model=_stalling(stage))
    live_baseline.run_stage(stage, model=_stalling(stage), rerun_infra=True)
    live_baseline.run_stage(stage, model=_stalling(stage), rerun_infra=True)

    samples = live_baseline.queue(stage)

    assert live_baseline._infra_retries(stage, samples) == []
    assert live_baseline._attempts(stage.log_path) == {str(samples[0].id): 3}


def test_the_rerun_leaves_the_trials_that_the_agent_cut_alone(
    stage: live_baseline.Stage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tasks_module, "load_study", lambda: _study(tokens=100))
    samples = live_baseline.queue(stage)
    model = oracle_agent([instance_of(sample) for sample in samples])

    live_baseline.run_stage(stage, model=model)

    rows = live_baseline._rows(stage.log_path)
    assert rows[0]["hit_guard"] == "token"
    assert rows[0]["outcome"] == "failure"
    assert live_baseline._infra_retries(stage, samples) == []
