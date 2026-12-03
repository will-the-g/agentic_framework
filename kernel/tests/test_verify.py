"""Guarantee: a node can check that its own log rebuilds the state it stores.

Guarantees guarded here:
- a clean node verifies: every version rebuilds to the hash the node stores;
- a tampered event fails at the version that holds it;
- a tampered hash fails at the version it belongs to.
"""

from __future__ import annotations

from conftest import FakeClock, build_seeded_node
from statekernel import Node, Operation, Proposal, Runtime, verify


def _built_node() -> Node:
    """A node with two versions: one that adds a fact and one that changes it."""
    runtime = Runtime(build_seeded_node(), clock=FakeClock())
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "t", "value": "v", "source": "model"},
                    },
                )
            ],
        )
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(type="update_entry", parameters={"id": 4, "fields": {"value": "v2"}})
            ],
        )
    )
    return runtime.node


def test_a_clean_node_verifies() -> None:
    assert verify(_built_node()) == []


def test_a_tampered_event_fails_at_its_version() -> None:
    node = _built_node()
    node.events[1].operation["parameters"]["fields"]["value"] = "tampered"

    mismatched = verify(node)

    assert mismatched == [2]


def test_a_tampered_hash_fails_at_its_version() -> None:
    node = _built_node()
    node.version_index[2] = "0" * 64

    mismatched = verify(node)

    assert mismatched == [2]


def test_a_tampered_genesis_fails_from_version_zero() -> None:
    """The whole log rebuilds from the genesis, so a tampered genesis moves every version."""
    node = _built_node()
    node.genesis["entries"]["1"]["fields"]["description"] = "tampered"

    mismatched = verify(node)

    assert mismatched[0] == 0
    assert set(mismatched) == {0, 1, 2}
