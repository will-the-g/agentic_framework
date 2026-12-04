"""Guarantee: the prompt shows the recorded tool results, so a model can name them.

A fact with a tool source has to name the tool result it came from, and the only
place the model can learn that id is the text it reads.

Guarantees guarded here:
- a node with two recorded tool results renders both ids, under both formats;
- the id a model reads from the text is the id the provenance check accepts;
- the rendering is the same on every call;
- a node without tool results renders exactly the text it rendered before;
- only the ten most recent tool results are shown.
"""

from __future__ import annotations

from conftest import FakeClock, build_seeded_node
from statekernel import (
    STRICT_PROFILE,
    Operation,
    Proposal,
    Runtime,
    build_view,
    compact_render,
    render,
)

BEFORE_TOOL_RESULTS = """SYSTEM STATE
Current Version: 0

ACTIVE GOALS
Goal (ID: 1, Priority: high): Prepare a launch brief

RELEVANT FACTS
Fact (ID: 2, source: user): Small businesses in North America

QUEUED TASKS
Task (ID: 3, Goal ID: 1, assigned to planner, status: pending): Draft the brief

RECENT APPLIED OPERATIONS (Summary)
(none)"""


def _tool_result(tool_name: str, status: str = "completed") -> Operation:
    """An operation that records the result of a tool call."""
    return Operation(
        type="record_tool_result",
        parameters={
            "tool_name": tool_name,
            "parameters": {"q": tool_name},
            "status": status,
            "output": {"hits": 1},
        },
    )


def _runtime_with_results(*tool_names: str) -> Runtime:
    """A runtime with one recorded tool result per name."""
    runtime = Runtime(build_seeded_node(), clock=FakeClock())
    for index, tool_name in enumerate(tool_names, start=1):
        runtime.apply_proposal(
            Proposal(proposal_id=f"t{index}", operations=[_tool_result(tool_name)], author="tool")
        )
    return runtime


def _tool_event_id(rendered: str, tool_name: str) -> str:
    """The id of a recorded tool result, read from the rendered text."""
    for line in rendered.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0].startswith("ev_") and parts[1] == tool_name:
            return parts[0]
    raise AssertionError(f"no tool result for {tool_name} in the rendered text")


def test_two_recorded_tool_results_render_both_ids() -> None:
    runtime = _runtime_with_results("search", "fetch")

    annotated = render(build_view(runtime.node))
    compact = compact_render(runtime.node)

    first = runtime.node.events[0].event_id
    second = runtime.node.events[1].event_id
    for text in (annotated, compact):
        assert "RECORDED TOOL RESULTS" in text
        assert f"{first} search completed" in text
        assert f"{second} fetch completed" in text


def test_the_rendered_id_is_the_one_the_provenance_check_accepts() -> None:
    runtime = Runtime(build_seeded_node(), clock=FakeClock(), profile=STRICT_PROFILE)
    runtime.apply_proposal(
        Proposal(proposal_id="t", operations=[_tool_result("search")], author="tool")
    )
    tool_event = _tool_event_id(runtime.render_prompt(), "search")

    runtime.apply_proposal(
        Proposal(
            proposal_id="fact",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {
                            "type": "found",
                            "value": 1,
                            "source": "tool",
                            "tool_event": tool_event,
                        },
                    },
                )
            ],
        )
    )

    assert runtime.node.entries[4].fields["tool_event"] == tool_event


def test_the_rendering_is_deterministic() -> None:
    runtime = _runtime_with_results("search", "fetch")

    assert render(build_view(runtime.node)) == render(build_view(runtime.node))
    assert compact_render(runtime.node) == compact_render(runtime.node)


def test_a_node_without_tool_results_renders_what_it_rendered_before() -> None:
    rendered = render(build_view(build_seeded_node()))

    assert rendered == BEFORE_TOOL_RESULTS
    assert "TOOL RESULTS" not in rendered


def test_only_the_ten_most_recent_tool_results_are_shown() -> None:
    runtime = _runtime_with_results(*[f"tool{index}" for index in range(12)])

    rendered = render(build_view(runtime.node))
    lines = [line for line in rendered.splitlines() if line.startswith("ev_")]

    assert len(lines) == 10
    assert "tool1 completed" not in rendered
    assert "tool2 completed" in rendered
    assert "tool11 completed" in rendered


def test_the_section_carries_no_output_text() -> None:
    runtime = _runtime_with_results("search")

    rendered = render(build_view(runtime.node))

    assert "hits" not in rendered
