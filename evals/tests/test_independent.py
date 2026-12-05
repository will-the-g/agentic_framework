"""Guarantee: the independent check and the grader agree on every scripted run.

Guarantees guarded here:
- on the trials of the scripted agents, the independent check gives the same four
  values as the grader;
- the independent check is stricter than the grader on the count, and that shows;
- a trial of a run is read back from its log and checked again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import read_eval_log

from analysis.independent_check import disagreements_in
from generator.grammar import KIND_IRRELEVANT, KIND_NONE, KIND_TOOL
from generator.instances import Instance, generate
from scorers.grader import grade
from scorers.independent import check
from tasks.agents import oracle_agent, random_agent, stale_agent
from tasks.tasks import make_task

TEMPLATES = ("trip_budget", "shipping_cost")
KINDS = (KIND_TOOL, KIND_NONE, KIND_IRRELEVANT)


def _run(agent: Any, tmp_path: Path, name: str) -> list[Any]:
    """The trials of one scripted agent over the templates and kinds of the test."""
    instances = [generate(template, kind, 1) for template in TEMPLATES for kind in KINDS]
    task = make_task("n", templates=TEMPLATES, kinds=KINDS, seeds=1)
    task.epochs = 1
    eval_set(
        task,
        model=agent(instances),
        log_dir=str(tmp_path / name),
        display="none",
        log_dir_allow_dirty=True,
    )
    logs = sorted((tmp_path / name).glob("*.eval"))
    return list(read_eval_log(str(logs[-1])).samples or [])


def test_the_independent_check_agrees_with_the_grader(tmp_path: Path) -> None:
    for name, agent in (("oracle", oracle_agent), ("stale", stale_agent), ("random", random_agent)):
        for sample in _run(agent, tmp_path, name):
            instance = _instance_of(sample)
            graded = dict((sample.scores or {})["grader"].value)
            checked = check(
                _submission_of(sample),
                instance,
                dict((sample.store or {}).get("world", {})),
            )
            assert checked == graded, (name, sample.id, checked, graded)


def _submission_of(sample: Any) -> dict[str, float] | None:
    """The answer a trial handed in, or nothing when it handed in none."""
    submission = (sample.store or {}).get("submission")
    return dict(submission) if isinstance(submission, dict) else None


def test_the_check_is_stricter_on_the_count() -> None:
    instance = generate("trip_budget", KIND_TOOL, 1)
    world = instance.oracle_world
    exact = dict(instance.oracle)
    almost = {**exact, "count": exact["count"] + 0.005}

    assert check(exact, instance, world)["success"] == 1
    assert check(almost, instance, world)["success"] == 0
    assert grade(almost, instance.oracle, instance.stale, world, instance.oracle_world,
                 instance.spec.kind, instance.spec.tolerance)["success"] == 1


def test_a_run_is_checked_again_from_its_log(tmp_path: Path) -> None:
    _run(oracle_agent, tmp_path, "again")

    assert disagreements_in(tmp_path / "again") == []


def _instance_of(sample: Any) -> Instance:
    """The instance a trial ran, rebuilt from its metadata."""
    from tasks.tasks import instance_of

    return instance_of(sample)
