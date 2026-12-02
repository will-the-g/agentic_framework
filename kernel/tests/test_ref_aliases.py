"""Guarantee: proposal-local aliases name entries created earlier in the same proposal.

Guarantees guarded here:
- an alias resolves to the concrete id, and the stored event holds that id, not the alias;
- the replay of every version still equals the live state;
- a duplicate, forward, unknown or malformed alias is refused with its own rule;
- an alias from an earlier proposal is unknown;
- aliases work wherever an id is accepted.
"""

from __future__ import annotations

import pytest

from statekernel import (
    Entry,
    Node,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    replay,
    state_hash,
)


def _add(kind: str, fields: dict, ref: str | None = None, **extra) -> Operation:
    params: dict = {"kind": kind, "fields": fields}
    if ref is not None:
        params["ref"] = ref
    params.update(extra)
    return Operation(type="add_entry", parameters=params)


def _entries(node: Node) -> dict[int, Entry]:
    return {entry_id: entry.model_copy(deep=True) for entry_id, entry in node.entries.items()}


def test_an_alias_resolves_to_the_concrete_id_in_the_stored_event(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                _add("goal", {"description": "Ship the kernel", "priority": "high"}, ref="ship"),
                _add(
                    "task",
                    {
                        "goal_id": {"ref": "ship"},
                        "description": "Write the docs",
                        "assigned_to": "planner",
                    },
                ),
            ],
        )
    )

    goal_event, task_event = runtime.root.events
    assert "ref" not in goal_event.operation["parameters"]
    assert "ref" not in task_event.operation["parameters"]
    goal_id = goal_event.operation["parameters"]["id"]
    assert task_event.operation["parameters"]["fields"]["goal_id"] == goal_id
    assert runtime.root.entries[goal_id].kind == "goal"


def test_replay_at_every_version_equals_the_live_state_after_an_alias(runtime: Runtime) -> None:
    snapshots = {0: _entries(runtime.root)}
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                _add("goal", {"description": "Ship the kernel", "priority": "high"}, ref="ship"),
                _add(
                    "task",
                    {
                        "goal_id": {"ref": "ship"},
                        "description": "Write the docs",
                        "assigned_to": "planner",
                    },
                ),
            ],
        )
    )
    snapshots[1] = _entries(runtime.root)

    live = runtime.root
    for version, expected in snapshots.items():
        rebuilt = replay(live, version)
        assert rebuilt.entries == expected
        assert state_hash(rebuilt) == live.version_index[version]


@pytest.mark.parametrize(
    ("proposal", "stage", "rule"),
    [
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    _add("goal", {"description": "A", "priority": "high"}, ref="g"),
                    _add("goal", {"description": "B", "priority": "high"}, ref="g"),
                ],
            ),
            "parameters",
            "duplicate_ref",
            id="duplicate_ref",
        ),
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="update_entry",
                        parameters={"id": {"ref": "g"}, "fields": {"priority": "low"}},
                    ),
                    _add("goal", {"description": "A", "priority": "high"}, ref="g"),
                ],
            ),
            "parameters",
            "forward_ref",
            id="forward_ref",
        ),
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    _add(
                        "goal",
                        {"description": "A", "priority": "high"},
                        ref="g",
                        depends_on=[{"ref": "g"}],
                    ),
                ],
            ),
            "parameters",
            "forward_ref",
            id="forward_ref_at_the_defining_operation",
        ),
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="update_entry",
                        parameters={"id": {"ref": "g"}, "fields": {"priority": "low"}},
                    ),
                ],
            ),
            "references",
            "unknown_ref",
            id="unknown_ref",
        ),
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="update_entry",
                        parameters={"id": {"ref": "Not An Alias"}, "fields": {"priority": "low"}},
                    ),
                ],
            ),
            "parameters",
            "bad_ref_syntax",
            id="bad_ref_syntax",
        ),
        pytest.param(
            Proposal(
                proposal_id="p",
                operations=[
                    Operation(
                        type="update_entry",
                        parameters={"id": {"ref": "g", "extra": 1}, "fields": {"priority": "low"}},
                    ),
                ],
            ),
            "parameters",
            "bad_ref_syntax",
            id="bad_ref_syntax_extra_key",
        ),
    ],
)
def test_each_alias_mistake_is_refused_with_its_own_rule(
    runtime: Runtime, proposal: Proposal, stage: str, rule: str
) -> None:
    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(proposal)
    assert error.value.stage == stage
    assert error.value.rule == rule


def test_an_alias_from_an_earlier_proposal_is_unknown(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[_add("goal", {"description": "A", "priority": "high"}, ref="g")],
        )
    )

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p2",
                operations=[
                    Operation(
                        type="update_entry",
                        parameters={"id": {"ref": "g"}, "fields": {"priority": "low"}},
                    )
                ],
            )
        )
    assert error.value.stage == "references"
    assert error.value.rule == "unknown_ref"


def test_an_alias_works_wherever_an_id_is_accepted(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[
                _add("fact", {"type": "m", "value": "v", "source": "model"}, ref="f1"),
                _add("fact", {"type": "n", "value": "w", "source": "model"}, ref="f2"),
                Operation(
                    type="retract_entry", parameters={"id": {"ref": "f2"}, "reason": "not needed"}
                ),
                _add("goal", {"description": "A", "priority": "high"}, ref="g"),
                Operation(
                    type="update_entry",
                    parameters={"id": {"ref": "g"}, "fields": {"priority": "low"}},
                ),
                Operation(
                    type="link",
                    parameters={"id": {"ref": "g"}, "depends_on": [{"ref": "f1"}]},
                ),
                _add(
                    "task",
                    {"goal_id": {"ref": "g"}, "description": "T", "assigned_to": "planner"},
                    depends_on=[{"ref": "f1"}],
                ),
            ],
        )
    )

    fact = next(
        entry for entry in runtime.root.entries.values() if entry.fields.get("type") == "m"
    )
    retracted = next(
        entry for entry in runtime.root.entries.values() if entry.fields.get("type") == "n"
    )
    goal = next(
        entry for entry in runtime.root.entries.values() if entry.fields.get("description") == "A"
    )
    task = next(
        entry
        for entry in runtime.root.entries.values()
        if entry.kind == "task" and entry.fields.get("description") == "T"
    )
    assert retracted.validity == "retracted"
    assert goal.depends_on == [fact.id]
    assert goal.fields["priority"] == "low"
    assert task.depends_on == [fact.id]
    assert task.fields["goal_id"] == goal.id
