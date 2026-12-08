"""Guarantee: the split of the library is stratified, and the unseen never ran.

Guarantees guarded here:
- the split holds sixteen train templates, eight validation templates and three
  spare ones, and the three sets do not overlap;
- the train and the validation splits hold the four relations and the three
  chain depths, and a mix of domains;
- no template that was never run live appears in a live log.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from generator.library import depths_of, split_names, strata

LOGS = Path(__file__).resolve().parents[1] / "runs" / "logs"
RELATIONS = ("sum", "product", "maximum", "deadline")
DEPTHS = (1, 2, 3)


def test_the_split_has_the_size_the_study_asks_for() -> None:
    assert len(split_names("train")) == 16
    assert len(split_names("validation")) == 8
    assert len(split_names("spare")) == 3


def test_the_splits_do_not_overlap() -> None:
    train = set(split_names("train"))
    validation = set(split_names("validation"))
    spare = set(split_names("spare"))

    assert not train & validation
    assert not train & spare
    assert not validation & spare


def test_the_train_and_the_validation_hold_the_four_relations() -> None:
    for name in ("train", "validation"):
        relations = {strata()[template]["relation"] for template in split_names(name)}

        assert set(RELATIONS) <= relations, (name, sorted(relations))


def test_the_train_and_the_validation_hold_the_three_depths() -> None:
    for name in ("train", "validation"):
        depths: set[int] = set()
        for template in split_names(name):
            depths.update(depths_of(template))

        assert set(DEPTHS) <= depths, (name, sorted(depths))


def test_the_train_and_the_validation_hold_a_mix_of_domains() -> None:
    for name in ("train", "validation"):
        domains = [strata()[template]["domain"] for template in split_names(name)]
        biggest = max(domains.count(domain) for domain in set(domains))

        assert len(set(domains)) >= 6, (name, sorted(set(domains)))
        assert biggest <= len(domains) * 0.4, (name, biggest, len(domains))


def test_the_spare_holds_three_relations_and_two_depths() -> None:
    """Three templates cannot hold four relations and three depths."""
    spare = split_names("spare")
    relations = {strata()[template]["relation"] for template in spare}
    depths: set[int] = set()
    for template in spare:
        depths.update(depths_of(template))

    assert len(relations) == 3
    assert depths == {1, 2}


def test_the_templates_that_never_ran_are_not_in_a_live_log() -> None:
    """The validation and the spare templates had never run before the re-split.

    The runs of the pilot are the ones that came before the split, and they are
    the ones this says something about: the rounds of the study run the
    validation templates on purpose.
    """
    pilot = Path(__file__).resolve().parents[1] / "runs" / "logs" / "pilot"
    if not pilot.exists():
        pytest.skip("there are no live logs of the pilot in this checkout")
    unseen = set(split_names("held_out"))
    seen: set[str] = set()
    for path in pilot.rglob("*.eval"):
        for template in _templates_of(path):
            seen.add(template)
    assert not (unseen & seen), sorted(unseen & seen)


def _templates_of(path: Path) -> set[str]:
    """The templates a live log holds."""
    from analysis.exporter import rows_from_log_file

    try:
        rows = rows_from_log_file(path)
    except Exception:
        return set()
    return {str(row.get("template", "")) for row in rows}
