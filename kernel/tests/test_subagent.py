"""Guarantee: the sub-agent pattern works with the kernel as it is.

A sub-agent is a tool call. The host gives it a prompt, it may keep its own kernel
instance, and the text it returns is recorded in the parent with record_tool_request
and record_tool_result. The parent then turns that text into an ordinary entry with
add_entry.

Guarantees guarded here:
- the sub-agent's own runtime keeps its own entries and its own log;
- the parent records the call and the returned text as two events;
- the parent turns the returned text into an entry of its own;
- replaying either runtime reproduces it exactly.
"""

from __future__ import annotations

from conftest import FakeClock, assert_node_equal
from statekernel import Operation, Proposal, Runtime, replay

ANSWER = "the risk is supply"


def _host_and_worker() -> tuple[Runtime, Runtime]:
    """The host runtime, and the sub-agent's own runtime."""
    return Runtime(clock=FakeClock()), Runtime(clock=FakeClock())


def _call_worker(text: str) -> Proposal:
    """The proposal the host makes when it calls the sub-agent."""
    return Proposal(
        proposal_id="call_worker",
        author="tool",
        operations=[
            Operation(
                type="record_tool_request",
                parameters={"tool_name": "sub_agent", "parameters": {"prompt": "find the risk"}},
            ),
            Operation(
                type="record_tool_result",
                parameters={
                    "tool_name": "sub_agent",
                    "parameters": {"prompt": "find the risk"},
                    "status": "completed",
                    "output": text,
                },
            ),
        ],
    )


def _take_the_answer(text: str) -> Proposal:
    """The proposal the parent makes when it turns the returned text into an entry."""
    return Proposal(
        proposal_id="take_the_answer",
        operations=[
            Operation(
                type="add_entry",
                parameters={
                    "kind": "fact",
                    "fields": {"type": "risk", "value": text, "source": "tool"},
                },
            )
        ],
    )


def test_the_sub_agent_keeps_its_own_kernel_instance() -> None:
    host, worker = _host_and_worker()

    worker.apply_proposal(
        Proposal(
            proposal_id="worker_work",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "risk", "value": "supply", "source": "model"},
                    },
                )
            ],
        )
    )

    assert len(worker.node.entries) == 1
    assert len(host.node.entries) == 0
    assert [event.type for event in worker.node.events] == ["add_entry"]


def test_the_parent_records_the_call_and_the_returned_text() -> None:
    host, _worker = _host_and_worker()

    host.apply_proposal(_call_worker(ANSWER))

    assert [event.type for event in host.node.events] == [
        "record_tool_request",
        "record_tool_result",
    ]
    request = host.node.events[0].operation["parameters"]
    result = host.node.events[1].operation["parameters"]
    assert request["tool_name"] == "sub_agent"
    assert result["output"] == ANSWER


def test_the_parent_turns_the_returned_text_into_an_entry() -> None:
    host, _worker = _host_and_worker()

    host.apply_proposal(_call_worker(ANSWER))
    host.apply_proposal(_take_the_answer(ANSWER))

    entries = list(host.node.entries.values())
    assert len(entries) == 1
    assert entries[0].fields["value"] == ANSWER
    assert entries[0].kind == "fact"


def test_replaying_both_runtimes_reproduces_them() -> None:
    host, worker = _host_and_worker()
    worker.apply_proposal(
        Proposal(
            proposal_id="worker_work",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "risk", "value": "supply", "source": "model"},
                    },
                )
            ],
        )
    )
    host.apply_proposal(_call_worker(ANSWER))
    host.apply_proposal(_take_the_answer(ANSWER))

    assert_node_equal(worker.node, replay(worker.node, worker.node.version))
    assert_node_equal(host.node, replay(host.node, host.node.version))
