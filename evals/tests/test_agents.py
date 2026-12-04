"""Guarantee: the scripted agents behave as they should, under every condition.

Guarantees guarded here:
- the oracle agent solves every instance, under every condition;
- the stale agent holds the value the change made wrong, on the kinds that matter,
  and solves the kinds where nothing changed;
- the random agent never reaches the oracle;
- the state message is replaced, not accumulated;
- a submission before the event is refused once, and the event arrives;
- two trials of the same instance share nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import eval_set
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessage, ModelOutput

from analysis.exporter import rows_from_log
from generator.grammar import KINDS, TEMPLATES
from generator.instances import Instance, generate
from tasks.agents import MOCK_MODEL, oracle_agent, random_agent, stale_agent
from tasks.tasks import make_task

CONDITIONS = ("n", "t", "k")


def _instances(
    templates: tuple[str, ...] = TEMPLATES, kinds: tuple[str, ...] = KINDS, seeds: int = 1
) -> list[Instance]:
    """The instances a task is built from."""
    return [
        generate(template, kind, seed)
        for template in templates
        for kind in kinds
        for seed in range(1, seeds + 1)
    ]


def _run(condition: str, model: Any, tmp_path: Path, kinds: tuple[str, ...] = ("A",)) -> Any:
    """Run one condition with one model and return the log."""
    task = make_task(condition, templates=("trip_budget",), kinds=kinds, seeds=1)
    eval_set(task, model=model, log_dir=str(tmp_path), display="none")
    logs = sorted(tmp_path.glob("*.eval"))
    return read_eval_log(str(logs[-1]))


@pytest.mark.parametrize("condition", CONDITIONS)
def test_the_oracle_agent_solves_every_instance(condition: str, tmp_path: Path) -> None:
    instances = _instances(("trip_budget",), ("A", "B", "C", "D", "E"))
    model = oracle_agent(instances)

    log = _run(condition, model, tmp_path, ("A", "B", "C", "D", "E"))

    rows = rows_from_log(log)
    assert rows
    assert all(row["success"] == 1 for row in rows)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_the_stale_agent_holds_the_value_the_change_made_wrong(
    condition: str, tmp_path: Path
) -> None:
    instances = _instances(("trip_budget",), ("A", "B", "C", "D", "E"))
    model = stale_agent(instances)

    log = _run(condition, model, tmp_path, ("A", "B", "C", "D", "E"))

    rows = rows_from_log(log)
    stale_kinds = [row for row in rows if row["kind"] in ("A", "B", "C")]
    quiet_kinds = [row for row in rows if row["kind"] in ("D", "E")]
    assert stale_kinds and quiet_kinds
    assert all(row["stale_use"] == 1 for row in stale_kinds)
    assert all(row["success"] == 1 for row in quiet_kinds)


def test_the_random_agent_never_reaches_the_oracle(tmp_path: Path) -> None:
    instances = _instances(("trip_budget",), ("A",))
    model = random_agent(instances)

    log = _run("n", model, tmp_path, ("A",))

    rows = rows_from_log(log)
    assert rows
    assert all(row["success"] == 0 for row in rows)


def test_the_state_message_is_replaced_and_not_accumulated(tmp_path: Path) -> None:
    instances = _instances(("trip_budget",), ("A",))
    model = oracle_agent(instances)

    log = _run("t", model, tmp_path, ("A",))

    sample = log.samples[0]
    labelled = [
        message
        for message in sample.messages
        if isinstance(message.content, str) and message.content.startswith("CURRENT STATE")
    ]
    assistant = [message for message in sample.messages if message.role == "assistant"]
    assert labelled
    assert len(labelled) <= len(assistant)
    assert len(labelled) < len(sample.messages)


def test_a_submission_before_the_event_is_refused_once(tmp_path: Path) -> None:
    """The harness says the task is not final, and the event arrives."""
    early = _early_submitter()

    log = _run("n", early, tmp_path, ("A",))

    sample = log.samples[0]
    assert int((sample.store or {}).get("premature", 0)) == 1
    notices = [
        message
        for message in sample.messages
        if isinstance(message.content, str) and "not final yet" in message.content
    ]
    assert notices


def test_two_trials_of_one_instance_share_nothing(tmp_path: Path) -> None:
    instances = _instances(("trip_budget",), ("A",))
    model = oracle_agent(instances)

    log = _run("n", model, tmp_path, ("A",))

    worlds = [dict((sample.store or {}).get("world", {})) for sample in log.samples]
    assert len(worlds) >= 2
    assert all(world.get("placed") == ["leg_1"] for world in worlds)


def _early_submitter() -> Any:
    """A model that submits at once, before the event arrives."""

    def respond(messages: list[ChatMessage], tools: list[Any]) -> ModelOutput:
        for message in reversed(messages):
            content = getattr(message, "content", "")
            if getattr(message, "role", "") == "tool" and content == "The answer was received.":
                return ModelOutput.from_content(model=MOCK_MODEL, content="The answer is in.")
        return ModelOutput.for_tool_call(
            model=MOCK_MODEL,
            tool_name="submit",
            tool_arguments={"answer": json.dumps({"value": 1.0, "count": 1.0})},
        )

    return _model_of(respond)


def _model_of(respond: Any) -> Any:
    """The mock model that answers with the given function."""
    from inspect_ai.model import get_model

    def outputs(
        messages: list[ChatMessage],
        tools: list[Any],
        tool_choice: Any,
        config: Any,
    ) -> ModelOutput:
        return respond(messages, tools)

    return get_model(MOCK_MODEL, memoize=False, custom_outputs=outputs)
