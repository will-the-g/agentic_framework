"""Guarantee: a turn is exactly one model call.

Guarantees guarded here:
- the model is called once per turn, and the calls are counted;
- the turn limit binds on the model calls;
- the exporter counts the calls of a trial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessage, Model, ModelOutput, get_model

from analysis.exporter import rows_from_log
from generator.instances import generate
from tasks.tasks import make_task

MOCK_MODEL = "mockllm/scripted"


def _counting_model(calls: list[int]) -> Model:
    """A model that counts its calls and always asks for a tool."""
    from inspect_ai.tool import ToolInfo

    def respond(messages: list[ChatMessage], tools: list[ToolInfo]) -> ModelOutput:
        calls.append(len(messages))
        return ModelOutput.for_tool_call(
            model=MOCK_MODEL, tool_name="list_legs", tool_arguments={}
        )

    def outputs(
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: Any,
        config: Any,
    ) -> ModelOutput:
        return respond(messages, tools)

    return get_model(MOCK_MODEL, memoize=False, custom_outputs=outputs)


def _run(model: Model, tmp_path: Path) -> Any:
    """Run one condition with one model and return the log.

    The token limit is lifted here: the model asks for the world on every turn, so
    the prompt grows and the token limit would bind before the turn limit.
    """
    task = make_task("n", templates=("trip_budget",), kinds=("A",), seeds=1)
    task.token_limit = 1_000_000
    task.epochs = 1
    eval_set(task, model=model, log_dir=str(tmp_path), display="none")
    logs = sorted(tmp_path.glob("*.eval"))
    return read_eval_log(str(logs[-1]))


def test_one_model_call_per_turn(tmp_path: Path) -> None:
    calls: list[int] = []

    log = _run(_counting_model(calls), tmp_path)

    sample = log.samples[0]
    store = dict(sample.store)
    assert store["calls"] == store["turns"]
    assert len(calls) == store["calls"]
    assert store["calls"] >= 1


def test_the_turn_limit_binds_on_the_model_calls(tmp_path: Path) -> None:
    calls: list[int] = []

    log = _run(_counting_model(calls), tmp_path)

    sample = log.samples[0]
    store = dict(sample.store)
    assert store["turns"] == 25
    assert store["calls"] == 25
    assert len(calls) == 25


def test_the_exporter_counts_the_calls_of_a_trial(tmp_path: Path) -> None:
    calls: list[int] = []

    log = _run(_counting_model(calls), tmp_path)

    rows = rows_from_log(log)
    assert rows
    assert rows[0]["calls"] == rows[0]["turns"]


def test_the_instances_of_a_run_are_the_same_every_time() -> None:
    first = generate("trip_budget", "A", 1)
    second = generate("trip_budget", "A", 1)

    assert first.hash == second.hash
