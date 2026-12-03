"""Guarantee: the node comparison is strict enough to catch a broken replay.

The helper compares a rebuilt node with the live node in every part: the entries,
the events, the version, the version index, the genesis snapshot and the id counter.
"""

from __future__ import annotations

import pytest

from conftest import FakeClock, assert_node_equal, build_seeded_root
from statekernel import Operation, Proposal, Runtime


def _runtime() -> Runtime:
    return Runtime(build_seeded_root(), clock=FakeClock())


def _add_one(runtime: Runtime) -> None:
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


def test_two_identical_nodes_are_equal() -> None:
    runtime = _runtime()
    _add_one(runtime)

    assert_node_equal(runtime.root, runtime.root.model_copy(deep=True))


def test_the_comparison_fails_when_the_event_log_is_empty() -> None:
    runtime = _runtime()
    _add_one(runtime)
    rebuilt = runtime.root.model_copy(deep=True)
    rebuilt.events = []

    with pytest.raises(AssertionError, match="events"):
        assert_node_equal(runtime.root, rebuilt)


def test_the_comparison_fails_when_a_version_index_entry_differs() -> None:
    runtime = _runtime()
    _add_one(runtime)
    rebuilt = runtime.root.model_copy(deep=True)
    rebuilt.version_index = {version: "0" * 64 for version in rebuilt.version_index}

    with pytest.raises(AssertionError, match="version_index"):
        assert_node_equal(runtime.root, rebuilt)


def test_the_comparison_fails_when_the_genesis_snapshot_differs() -> None:
    runtime = _runtime()
    _add_one(runtime)
    rebuilt = runtime.root.model_copy(deep=True)
    rebuilt.genesis = {"entries": {}, "next_id": 1}

    with pytest.raises(AssertionError, match="genesis"):
        assert_node_equal(runtime.root, rebuilt)


def test_the_comparison_covers_the_event_log() -> None:
    """The event log is part of the node, so a replay that alters it is caught."""
    runtime = _runtime()
    _add_one(runtime)
    rebuilt = runtime.root.model_copy(deep=True)
    rebuilt.events[0].proposal_id = "someone else"

    with pytest.raises(AssertionError, match="events"):
        assert_node_equal(runtime.root, rebuilt)
