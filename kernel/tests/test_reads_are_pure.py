"""Guarantee: reading the state never creates an event or a version."""

from __future__ import annotations

import pytest

from statekernel import (
    Operation,
    Proposal,
    Rejection,
    Runtime,
    build_view,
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
    _apply_one(runtime)
    before = runtime.node.model_dump(mode="json")

    build_view(runtime.node)
    render(build_view(runtime.node))
    recent_versions(runtime.node, 5)
    version_summary(runtime.node, runtime.node.version)
    replay(runtime.node, runtime.node.version)

    assert runtime.node.model_dump(mode="json") == before
    assert runtime.node.version == 1
    assert len(runtime.node.events) == 1


def test_reading_an_unknown_version_is_refused(runtime: Runtime) -> None:
    with pytest.raises(Rejection) as error:
        version_summary(runtime.node, 42)
    assert error.value.rule == "unknown_version"
