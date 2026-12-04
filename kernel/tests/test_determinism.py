"""Guarantee: the same proposals and the same clock give the same state and the same prompt."""

from __future__ import annotations

from conftest import FakeClock, build_seeded_node
from statekernel import Operation, Proposal, Runtime, build_view, render, state_hash

PROPOSALS = [
    [
        Operation(
            type="add_entry",
            parameters={
                "kind": "fact",
                "fields": {"type": "market_signal", "value": "growing", "source": "model"},
            },
        )
    ],
    [
        Operation(
            type="update_entry", parameters={"id": 3, "fields": {"status": "in_progress"}}
        ),
        Operation(
            type="record_tool_request",
            parameters={"tool_name": "market_data_api", "parameters": {"query": "benchmarks"}},
        ),
    ],
]


def _author(operations: list[Operation]) -> str:
    """The author of a proposal: the harness writes the tool calls."""
    return "tool" if any(op.type.startswith("record_tool_") for op in operations) else "model"


def _run() -> tuple[str, str]:
    runtime = Runtime(build_seeded_node(), clock=FakeClock())
    for index, operations in enumerate(PROPOSALS, start=1):
        runtime.apply_proposal(
            Proposal(
                proposal_id=f"p{index}",
                operations=operations,
                author=_author(operations),
            )
        )
    return state_hash(runtime.node), render(build_view(runtime.node))


def test_two_runs_give_the_same_state_hash_and_the_same_prompt() -> None:
    first_hash, first_prompt = _run()
    second_hash, second_prompt = _run()

    assert first_hash == second_hash
    assert first_prompt == second_prompt


def test_the_prompt_reports_the_state_it_was_built_from() -> None:
    runtime = Runtime(build_seeded_node(), clock=FakeClock())
    for index, operations in enumerate(PROPOSALS, start=1):
        runtime.apply_proposal(
            Proposal(
                proposal_id=f"p{index}",
                operations=operations,
                author=_author(operations),
            )
        )

    prompt = render(build_view(runtime.node))

    assert "Current Version: 2" in prompt
    assert "Fact (ID: 4, source: model): growing" in prompt
    assert "Task (ID: 3, Goal ID: 1, assigned to planner, status: in_progress)" in prompt
    assert "- version 2 result: success" in prompt
