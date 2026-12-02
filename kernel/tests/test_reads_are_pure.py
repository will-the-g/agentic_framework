"""Guarantee: reading the state never creates an event or a version."""

from __future__ import annotations

import pytest

from statekernel import (
    Node,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    attach_child,
    build_view,
    list_partitions,
    recent_versions,
    render,
    replay,
    version_summary,
)


def _apply_one(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "goal",
                        "fields": {"description": "G", "priority": "low"},
                    },
                )
            ],
        )
    )


def test_reads_leave_the_state_and_the_log_alone(runtime: Runtime) -> None:
    attach_child(runtime.root, Node(partition_id="child"))
    _apply_one(runtime)
    before = runtime.root.model_dump(mode="json")

    build_view(runtime.root)
    render(build_view(runtime.root))
    recent_versions(runtime.root, 5)
    version_summary(runtime.root, runtime.root.version)
    list_partitions(runtime.root)
    replay(runtime.root, runtime.root.version)

    assert runtime.root.model_dump(mode="json") == before
    assert runtime.root.version == 1
    assert len(runtime.root.events) == 1


def test_reads_of_a_child_see_only_that_child(runtime: Runtime) -> None:
    attach_child(runtime.root, Node(partition_id="child"))

    assert list_partitions(runtime.root) == ["child"]
    assert list_partitions(runtime.root.substates["child"]) == []


def test_reading_an_unknown_version_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        version_summary(runtime.root, 42)
    assert error.value.rule == "unknown_version"
