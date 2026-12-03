"""Shared fixtures: a fake clock and a pre-seeded initial state."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from statekernel import Entry, Node, Runtime, make_entry


class FakeClock:
    """A clock that advances one second per call, so runs are reproducible."""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start if start is not None else datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self._now += timedelta(seconds=1)
        return self._now


def build_seeded_entries() -> dict[int, Entry]:
    """A pre-seeded initial state: one goal, one fact and one task."""
    return {
        1: make_entry(
            "goal", {"description": "Prepare a launch brief", "priority": "high"}, 1
        ),
        2: make_entry(
            "fact",
            {
                "type": "user_context",
                "value": "Small businesses in North America",
                "source": "user",
            },
            2,
        ),
        3: make_entry(
            "task",
            {"goal_id": 1, "description": "Draft the brief", "assigned_to": "planner"},
            3,
        ),
    }


def build_seeded_root() -> Node:
    """A root node holding the pre-seeded initial state."""
    return Node(partition_id="root", entries=build_seeded_entries())


def assert_node_equal(live: Node, rebuilt: Node) -> None:
    """Assert that a rebuilt node equals the live node in every part.

    The comparison covers the whole model_dump: the entries, the events, the version,
    the version index, the genesis snapshot and the id counter.
    """
    live_dump = live.model_dump(mode="json")
    rebuilt_dump = rebuilt.model_dump(mode="json")
    if live_dump == rebuilt_dump:
        return
    for part in ("entries", "events", "version", "version_index", "genesis", "next_id"):
        assert rebuilt_dump.get(part) == live_dump.get(part), (
            f"the rebuilt node differs in {part}"
        )
    raise AssertionError("the rebuilt node differs from the live node")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def seeded_entries() -> dict[int, Entry]:
    return build_seeded_entries()


@pytest.fixture
def seeded_root() -> Node:
    return build_seeded_root()


@pytest.fixture
def runtime(seeded_root: Node, clock: FakeClock) -> Runtime:
    return Runtime(seeded_root, clock=clock)
