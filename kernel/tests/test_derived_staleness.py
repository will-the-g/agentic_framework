"""Guarantee: the stale flag is derived, never a setting.

The flag of an entry follows from the state: it is set when a dependency changes
and cleared when the model reviews the entry. There is no switch that turns the
derivation off, so a replay rebuilds the flags the live node holds.

Guarantees guarded here:
- a node built through a mix of operations replays to the same node at every
  version, stale flags and whole model_dump included;
- the flag of an entry follows its dependency, with no switch to hold it still.
"""

from __future__ import annotations

from conftest import FakeClock, build_seeded_node
from statekernel import Node, Operation, Proposal, Runtime, replay


def _add_fact(kind: str, value: str, **extra: object) -> Operation:
    """An operation that adds a fact."""
    params: dict[str, object] = {
        "kind": "fact",
        "fields": {"type": kind, "value": value, "source": "model"},
    }
    params.update(extra)
    return Operation(type="add_entry", parameters=params)


def _update(entry_id: int, value: str) -> Operation:
    """An operation that changes the value of an entry."""
    return Operation(type="update_entry", parameters={"id": entry_id, "fields": {"value": value}})


def _mixed_proposals() -> list[Proposal]:
    """The proposals that build a node through every kind of operation."""
    return [
        Proposal(
            proposal_id="p1",
            operations=[
                _add_fact("base", "one"),
                _add_fact("dependent", "two", depends_on=[4]),
            ],
        ),
        Proposal(proposal_id="p2", operations=[_update(4, "one, changed")]),
        Proposal(proposal_id="p3", operations=[_update(6, "one, changed twice")]),
        Proposal(
            proposal_id="p4",
            operations=[
                Operation(type="link", parameters={"id": 3, "depends_on": [7]}),
                _update(7, "one, changed three times"),
            ],
        ),
        Proposal(
            proposal_id="p5",
            operations=[Operation(type="retract_entry", parameters={"id": 8, "reason": "gone"})],
        ),
        Proposal(
            proposal_id="p6",
            operations=[Operation(type="confirm_entry", parameters={"id": 3})],
        ),
    ]


def _runtime_with_snapshots() -> tuple[Runtime, dict[int, dict]]:
    """A node built through the mixed proposals, with the state of every version."""
    runtime = Runtime(build_seeded_node(), clock=FakeClock())
    snapshots: dict[int, dict] = {0: runtime.node.model_dump(mode="json")}
    for proposal in _mixed_proposals():
        runtime.apply_proposal(proposal)
        snapshots[runtime.node.version] = runtime.node.model_dump(mode="json")
    return runtime, snapshots


def test_replay_at_every_version_equals_the_live_node(runtime: Runtime) -> None:
    runtime, snapshots = _runtime_with_snapshots()
    live = runtime.node

    for version, expected in snapshots.items():
        rebuilt = replay(live, version)
        assert rebuilt.model_dump(mode="json") == expected, f"version {version} differs"


def test_the_stale_flag_follows_the_dependency(runtime: Runtime) -> None:
    runtime, snapshots = _runtime_with_snapshots()
    entries = snapshots[2]["entries"]

    assert entries["5"]["stale"] is True
    assert entries["3"]["stale"] is False

    entries = snapshots[4]["entries"]
    assert entries["3"]["stale"] is True

    entries = snapshots[6]["entries"]
    assert entries["3"]["stale"] is False
    assert entries["5"]["stale"] is True


def test_every_version_is_in_the_index(runtime: Runtime) -> None:
    runtime, snapshots = _runtime_with_snapshots()

    assert sorted(runtime.node.version_index) == sorted(snapshots)
    assert sorted(replay(runtime.node, runtime.node.version).version_index) == sorted(snapshots)


def test_the_node_holds_no_staleness_setting() -> None:
    """The flag is a field of the entry, not a setting of the runtime."""
    runtime, _ = _runtime_with_snapshots()

    fields = Node.model_fields
    assert "derive_stale" not in fields
    assert not hasattr(runtime, "derive_stale")
