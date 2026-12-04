"""Guarantee: under the strict profile a fact that claims a tool source points at a
recorded tool result.

The kernel does not judge whether the fact is true; it checks where it came from.

Guarantees guarded here:
- a fact with source 'tool' and a recorded tool result is accepted;
- a fact with source 'tool' and no tool_event is refused;
- a fact with source 'tool' and an event id that is not a tool result is refused;
- the default and lean profiles do not check provenance;
- a tool result recorded earlier in the same proposal is enough.
"""

from __future__ import annotations

import pytest

from statekernel import (
    STRICT_PROFILE,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    get_profile,
)


def _tool_result_proposal() -> Proposal:
    """A proposal that records the result of a tool call."""
    return Proposal(
                author="tool",
        proposal_id="tool",
        operations=[
            Operation(
                type="record_tool_result",
                parameters={"tool_name": "search", "parameters": {}, "status": "completed"},
            )
        ],
    )


def _tool_fact_proposal(tool_event: str | None) -> Proposal:
    """A proposal that adds a fact that claims a tool source."""
    fields: dict[str, object] = {"type": "measured", "value": "42", "source": "tool"}
    if tool_event is not None:
        fields["tool_event"] = tool_event
    return Proposal(
        proposal_id="fact",
        operations=[
            Operation(
                type="add_entry",
                parameters={"kind": "fact", "fields": fields},
            )
        ],
    )


def _strict_runtime(seeded_node, clock) -> Runtime:
    """A runtime under the strict profile."""
    return Runtime(seeded_node, clock=clock, profile=STRICT_PROFILE)


def test_the_strict_profile_is_registered() -> None:
    assert get_profile("strict") is STRICT_PROFILE
    assert STRICT_PROFILE.name == "strict"
    assert STRICT_PROFILE.validators


def test_a_fact_with_a_recorded_tool_result_is_accepted(seeded_node, clock) -> None:
    runtime = _strict_runtime(seeded_node, clock)
    runtime.apply_proposal(_tool_result_proposal())
    tool_event = runtime.node.events[-1].event_id

    runtime.apply_proposal(_tool_fact_proposal(tool_event))

    assert runtime.node.version == 2
    assert runtime.node.entries[4].fields["tool_event"] == tool_event


def test_a_tool_fact_without_a_tool_event_is_refused(seeded_node, clock) -> None:
    runtime = _strict_runtime(seeded_node, clock)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(_tool_fact_proposal(None))

    assert error.value.stage == "policy"
    assert error.value.rule == "tool_source_unrecorded"
    assert error.value.op_index == 0
    assert error.value.field == "tool_event"
    assert error.value.expected is not None


def test_a_tool_fact_naming_an_event_that_is_not_a_tool_result_is_refused(
    seeded_node, clock
) -> None:
    runtime = _strict_runtime(seeded_node, clock)
    runtime.apply_proposal(
        Proposal(
                author="tool",
            proposal_id="request",
            operations=[
                Operation(
                    type="record_tool_request",
                    parameters={"tool_name": "search", "parameters": {}},
                )
            ],
        )
    )
    request_event = runtime.node.events[-1].event_id

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(_tool_fact_proposal(request_event))

    assert error.value.rule == "tool_source_unrecorded"
    assert request_event in error.value.message


def test_the_default_profile_does_not_check_provenance(seeded_node, clock) -> None:
    runtime = Runtime(seeded_node, clock=clock)

    runtime.apply_proposal(_tool_fact_proposal(None))

    assert runtime.node.version == 1
    assert runtime.node.entries[4].fields["source"] == "tool"
    assert runtime.node.entries[4].fields["tool_event"] is None


def test_a_tool_result_recorded_in_the_same_proposal_is_enough(seeded_node, clock) -> None:
    runtime = _strict_runtime(seeded_node, clock)
    tool_event = f"ev_{runtime.node.version + 1}_0001"

    runtime.apply_proposal(
        Proposal(
                author="tool",
            proposal_id="both",
            operations=[
                Operation(
                    type="record_tool_result",
                    parameters={"tool_name": "search", "parameters": {}, "status": "completed"},
                ),
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {
                            "type": "measured",
                            "value": "42",
                            "source": "tool",
                            "tool_event": tool_event,
                        },
                    },
                ),
            ],
        )
    )

    assert runtime.node.events[0].event_id == tool_event
    assert runtime.node.version == 1


def test_a_fact_that_claims_a_tool_source_later_is_refused(seeded_node, clock) -> None:
    runtime = _strict_runtime(seeded_node, clock)
    runtime.apply_proposal(
        Proposal(
            proposal_id="fact",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "measured", "value": "42", "source": "model"},
                    },
                )
            ],
        )
    )

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="claim",
                operations=[
                    Operation(
                        type="update_entry",
                        parameters={"id": 4, "fields": {"source": "tool"}},
                    )
                ],
            )
        )

    assert error.value.rule == "tool_source_unrecorded"
    assert error.value.op_index == 0
