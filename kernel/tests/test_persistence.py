"""Guarantee: a node can be saved and loaded back, and a file the kernel cannot
trust is refused.

Guarantees guarded here:
- a saved node loads back equal to the original, in every part;
- a loaded node carries on, with its ids and versions;
- a file whose log does not verify is refused;
- a file of an unknown schema version is refused;
- a failed save leaves the file that was there alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import FakeClock, build_seeded_node
from statekernel import (
    SCHEMA_VERSION,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    load_node,
    save_node,
)


def _runtime() -> Runtime:
    """A runtime with two versions: one that adds a fact and one that changes it."""
    runtime = Runtime(build_seeded_node(), clock=FakeClock())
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
    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(type="update_entry", parameters={"id": 4, "fields": {"value": "v2"}})
            ],
        )
    )
    return runtime


def test_a_saved_node_loads_back_equal(tmp_path: Path) -> None:
    runtime = _runtime()
    target = tmp_path / "node.json"

    save_node(runtime.node, target)
    loaded = load_node(target)

    assert loaded.model_dump(mode="json") == runtime.node.model_dump(mode="json")
    assert SCHEMA_VERSION == 1


def test_the_file_holds_the_schema_version_and_the_node(tmp_path: Path) -> None:
    runtime = _runtime()
    target = tmp_path / "node.json"

    save_node(runtime.node, target)
    raw = json.loads(target.read_text(encoding="utf-8"))

    assert raw["schema_version"] == SCHEMA_VERSION
    assert raw["node"]["version"] == 2


def test_a_loaded_node_carries_on_with_its_ids(tmp_path: Path) -> None:
    runtime = _runtime()
    target = tmp_path / "node.json"
    save_node(runtime.node, target)

    reloaded = Runtime.from_node(load_node(target), clock=FakeClock())
    reloaded.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "u", "value": "w", "source": "model"},
                    },
                )
            ],
        )
    )

    ids = [entry.id for entry in reloaded.node.entries.values()]
    assert len(ids) == len(set(ids))
    assert reloaded.node.version == 3
    assert reloaded.node.next_id == 7


def test_a_file_whose_log_does_not_verify_is_refused(tmp_path: Path) -> None:
    runtime = _runtime()
    target = tmp_path / "node.json"
    save_node(runtime.node, target)
    raw = json.loads(target.read_text(encoding="utf-8"))
    raw["node"]["events"][1]["operation"]["parameters"]["fields"]["value"] = "tampered"
    target.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(Rejection) as error:
        load_node(target)

    assert error.value.stage == "replay"
    assert error.value.rule == "log_inconsistent"
    assert "2" in error.value.message


def test_a_file_of_an_unknown_schema_version_is_refused(tmp_path: Path) -> None:
    runtime = _runtime()
    target = tmp_path / "node.json"
    save_node(runtime.node, target)
    raw = json.loads(target.read_text(encoding="utf-8"))
    raw["schema_version"] = 99
    target.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(Rejection) as error:
        load_node(target)

    assert error.value.rule == "unknown_schema_version"


def test_a_failed_save_leaves_the_file_that_was_there_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime()
    target = tmp_path / "node.json"
    save_node(runtime.node, target)
    before = target.read_text(encoding="utf-8")

    def refuse(_source, _target) -> None:
        raise OSError("the disk is full")

    monkeypatch.setattr("statekernel.persistence.os.replace", refuse)

    with pytest.raises(OSError):
        save_node(runtime.node, target)

    assert target.read_text(encoding="utf-8") == before
    assert not (tmp_path / "node.json.tmp").exists()
