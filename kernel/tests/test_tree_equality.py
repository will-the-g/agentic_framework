"""Guarantee: the tree comparison is strict enough to catch a broken replay.

The helper compares a rebuilt tree with the live tree in every part: the entries,
the events, the version, the version index, the genesis snapshot, the children, the
id counter and the profile.
"""

from __future__ import annotations

import pytest

from conftest import FakeClock, assert_tree_equal, build_seeded_root
from statekernel import Node, Operation, Proposal, Runtime


def _runtime() -> Runtime:
    return Runtime(build_seeded_root(), clock=FakeClock())


def test_two_identical_trees_are_equal() -> None:
    runtime = _runtime()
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

    assert_tree_equal(runtime.root, runtime.root.model_copy(deep=True))


def test_the_comparison_fails_when_the_event_log_is_empty() -> None:
    runtime = _runtime()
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
    rebuilt = runtime.root.model_copy(deep=True)
    rebuilt.events = []

    with pytest.raises(AssertionError, match="events"):
        assert_tree_equal(runtime.root, rebuilt)


def test_the_comparison_fails_when_a_version_index_entry_differs() -> None:
    runtime = _runtime()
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
    rebuilt = runtime.root.model_copy(deep=True)
    rebuilt.version_index = {version: "0" * 64 for version in rebuilt.version_index}

    with pytest.raises(AssertionError, match="version_index"):
        assert_tree_equal(runtime.root, rebuilt)


def test_the_comparison_fails_when_a_child_is_missing() -> None:
    runtime = _runtime()
    child = Node(partition_id="child")
    runtime.root.substates["child"] = child
    rebuilt = runtime.root.model_copy(deep=True)
    del rebuilt.substates["child"]

    with pytest.raises(AssertionError):
        assert_tree_equal(runtime.root, rebuilt)


def test_the_comparison_covers_the_event_log() -> None:
    """The event log is part of the tree, so a replay that alters it is caught."""
    runtime = _runtime()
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
    rebuilt = runtime.root.model_copy(deep=True)
    rebuilt.events[0].proposal_id = "someone else"

    with pytest.raises(AssertionError, match="events"):
        assert_tree_equal(runtime.root, rebuilt)
