"""Guarantee: a node writes only its own node, and the framework owns its own kinds.

Guarantees guarded here:
- a proposal from one partition may not write another;
- an unknown source partition is refused;
- a child may only be written while its delegation is pending;
- a caller may not write the framework's own entries;
- the hash of a node without children is unchanged.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from statekernel import Node, Operation, Proposal, Rejection, Runtime, attach_child, make_entry


def _fingerprint(node: Node) -> str:
    """The hash the kernel used before the tree was covered."""
    payload = {
        str(entry_id): node.entries[entry_id].model_dump(mode="json")
        for entry_id in sorted(node.entries)
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def test_the_hash_of_a_childless_node_is_unchanged(runtime: Runtime) -> None:
    from statekernel.models import state_hash

    assert state_hash(runtime.root) == _fingerprint(runtime.root)


def test_a_child_may_not_write_the_parent(runtime: Runtime) -> None:
    attach_child(runtime.root, Node(partition_id="child"))

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                target_partition_id=None,
                source_partition_id="child",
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

    assert error.value.stage == "references"
    assert error.value.rule == "scope_violation"
    assert error.value.field == "source_partition_id"


def test_a_child_may_not_write_a_sibling(runtime: Runtime) -> None:
    attach_child(runtime.root, Node(partition_id="first"))
    attach_child(runtime.root, Node(partition_id="second"))

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                target_partition_id="second",
                source_partition_id="first",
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

    assert error.value.stage == "references"
    assert error.value.rule == "scope_violation"


def test_an_unknown_source_partition_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                source_partition_id="nowhere",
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

    assert error.value.stage == "references"
    assert error.value.rule == "unknown_partition"


def test_a_child_without_a_pending_delegation_is_closed(runtime: Runtime) -> None:
    attach_child(runtime.root, Node(partition_id="child"))

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                target_partition_id="child",
                source_partition_id="child",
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

    assert error.value.stage == "references"
    assert error.value.rule == "child_closed"
    assert error.value.field == "target_partition_id"


def test_a_caller_may_not_add_a_framework_entry(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "delegation",
                            "fields": {"child_id": "worker", "brief": "do it"},
                        },
                    )
                ],
            )
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == "framework_kind"


def test_a_caller_may_not_update_a_framework_entry(runtime: Runtime) -> None:
    runtime.root.entries[9] = make_entry(
        "result",
        {
            "child_id": "worker",
            "delegation_id": 1,
            "status": "completed",
            "summary": "done",
        },
        9,
    )

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 9, "fields": {"summary": "again"}}
                    )
                ],
            )
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == "framework_kind"


def test_a_caller_may_not_retract_a_delegation(runtime: Runtime) -> None:
    runtime.root.entries[9] = make_entry(
        "delegation", {"child_id": "worker", "brief": "do it"}, 9
    )

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(type="retract_entry", parameters={"id": 9, "reason": "no"})
                ],
            )
        )

    assert error.value.stage == "semantics"
    assert error.value.rule == "framework_kind"


def test_a_caller_may_retract_a_result(runtime: Runtime) -> None:
    runtime.root.entries[9] = make_entry(
        "result",
        {
            "child_id": "worker",
            "delegation_id": 1,
            "status": "completed",
            "summary": "done",
        },
        9,
    )

    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[Operation(type="retract_entry", parameters={"id": 9, "reason": "no"})],
        )
    )

    assert runtime.root.entries[9].validity == "retracted"
