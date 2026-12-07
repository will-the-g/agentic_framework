"""Guarantee: the sealed sets are out of reach of every path that runs a model.

Guarantees guarded here:
- the library does not hold the sealed templates, and no split names them;
- generating a sealed task is refused while the seal holds;
- the sealed data is not readable while the seal holds;
- every sealed template passes the admission battery and agrees with its golden
  answer, on the short track and on the long track.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from generator import sealed
from generator.admission import admit_instance
from generator.grammar import KINDS
from generator.instances import generate
from generator.library import library, splits
from generator.sealed_golden import expected_answer, stale_answer
from scorers.sealed_rules import RULES

SEEDS = (1, 2, 3)


def test_the_library_does_not_hold_the_sealed_templates() -> None:
    assert sealed.sealed_names()
    assert not set(sealed.sealed_names()) & set(library())


def test_no_split_names_a_sealed_template() -> None:
    for name, templates in splits().items():
        assert not set(sealed.sealed_names()) & set(templates), name


def test_generating_a_sealed_task_is_refused() -> None:
    name = sealed.sealed_names()[0]

    with pytest.raises(RuntimeError):
        generate(name, "A", 1)


def test_the_seal_is_not_lifted() -> None:
    assert not sealed.frozen()


def test_the_sealed_data_is_not_readable_while_the_seal_holds() -> None:
    with pytest.raises(RuntimeError):
        sealed.require_freeze("read the sealed sets")


def test_the_sealed_templates_pass_the_battery() -> None:
    assert sealed.battery() == []


def test_the_sealed_templates_agree_with_their_golden_answers() -> None:
    for path in (sealed.HELD_OUT, sealed.HELD_OUT_BLIND, sealed.RESERVE):
        for record in sealed.records(path).get("templates", []):
            name = str(record["name"])
            for kind in KINDS:
                for seed in SEEDS:
                    instance = sealed.instance(name, kind, seed, path)
                    assert expected_answer(instance) == instance.oracle, (name, kind, seed)
                    assert stale_answer(instance) == instance.stale, (name, kind, seed)


def test_every_sealed_template_has_a_rule_and_a_spec() -> None:
    specs = sealed.records(sealed.SEALED_DIR / "specs.yaml").get("specs", {})
    for name in sealed.sealed_names():
        assert name in RULES, name
        assert name in specs, name


def test_the_manifest_holds_the_hash_of_every_record() -> None:
    import hashlib
    import json

    manifest = json.loads(sealed.MANIFEST.read_text(encoding="utf-8"))
    for path in (sealed.HELD_OUT, sealed.HELD_OUT_BLIND, sealed.RESERVE):
        for record in sealed.records(path).get("templates", []):
            name = str(record["name"])
            digest = hashlib.sha256(
                json.dumps(record, sort_keys=True).encode("utf-8")
            ).hexdigest()
            assert manifest["hashes"][name] == digest, name


def test_the_sealed_sets_hold_thirty_templates() -> None:
    assert len(sealed.sealed_names()) == 30


def test_the_battery_runs_on_an_instance_of_any_path() -> None:
    """The battery takes an instance, so a sealed task is checked like any other."""
    name = sealed.sealed_names()[0]
    instance = sealed.instance(name, "A", 1)

    checks = admit_instance(instance, lambda: instance, "list_x", "place_y")

    assert checks
    assert all(check.passed for check in checks)


def test_the_seal_is_a_file_and_not_a_name_in_the_library() -> None:
    assert Path(sealed.FREEZE).name == "FREEZE"
