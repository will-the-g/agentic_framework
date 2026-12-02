"""Guarantee: ids are unique across the tree, and replay preserves the children."""

from __future__ import annotations

from statekernel import Node, Operation, Proposal, Runtime, attach_child, make_entry, replay


def _child() -> Node:
    return Node(
        partition_id="child",
        entries={
            10: make_entry(
                "fact", {"type": "child_fact", "value": "v", "source": "system"}, 10, author="child"
            )
        },
    )


def test_new_ids_never_collide_with_an_attached_child(runtime: Runtime) -> None:
    attach_child(runtime.root, _child())

    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={"kind": "goal", "fields": {"description": "G", "priority": "low"}},
                )
            ],
        )
    )

    parent_ids = set(runtime.root.entries)
    child_ids = set(runtime.root.substates["child"].entries)
    assert not parent_ids & child_ids
    allocated = parent_ids - {1, 2, 3}
    assert allocated
    assert min(allocated) > max(child_ids)


def test_replay_preserves_child_nodes_and_their_ids(runtime: Runtime) -> None:
    attach_child(runtime.root, _child())
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "m", "value": "x", "source": "model"},
                    },
                )
            ],
        )
    )
    live = runtime.root

    rebuilt = replay(live, live.version)

    assert list(rebuilt.substates) == ["child"]
    assert set(rebuilt.substates["child"].entries) == {10}
    assert rebuilt.substates["child"].entries[10].id == 10
