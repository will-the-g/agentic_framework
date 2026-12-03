"""Guarantee: an id is never handed out twice, and replay preserves the ids."""

from __future__ import annotations

from statekernel import Operation, Proposal, Runtime, replay


def _add_goal(runtime: Runtime) -> None:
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


def test_a_new_id_never_collides_with_an_existing_entry(runtime: Runtime) -> None:
    _add_goal(runtime)

    ids = sorted(runtime.node.entries)
    assert ids == [1, 2, 3, 4]
    assert len(ids) == len(set(ids))


def test_replay_preserves_the_ids(runtime: Runtime) -> None:
    _add_goal(runtime)
    live = runtime.node

    rebuilt = replay(live, live.version)

    assert set(rebuilt.entries) == set(live.entries)
    assert rebuilt.entries[4].id == 4
    assert rebuilt.next_id == live.next_id
