"""Guarantee: the probe harness measures what it says it measures.

Guarantees guarded here:
- every scenario runs under every profile and reports the measurements;
- the same inputs give the same output, twice;
- confirming a stale entry creates no entry, rewriting it creates one per dependent;
- the compact rendering is smaller than the annotated one on the same state;
- the CLI writes the results file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from statekernel import probe


def test_every_scenario_runs_under_every_profile() -> None:
    results = probe.run_all()

    assert set(results) == {"default", "lean"}
    for scenarios in results.values():
        assert set(scenarios) == set(probe.SCENARIOS)
        for measurement in scenarios.values():
            assert measurement["steps"]
            assert measurement["events"] >= 0
            assert measurement["entries_created"] >= 0


def test_the_same_inputs_give_the_same_output() -> None:
    assert probe.run_all() == probe.run_all()


def test_confirming_creates_no_entry_and_rewriting_creates_one_per_dependent() -> None:
    results = probe.run_all(("default",))
    rewrite = results["default"]["stale_review_rewrite"]
    confirm = results["default"]["stale_review_confirm"]

    # Both ways build the same state; rewriting a fact leaves a superseding copy.
    assert rewrite["entries_created"] == 8
    assert confirm["entries_created"] == 5
    assert confirm["entries_created"] == rewrite["entries_created"] - 3


def test_the_stale_dependents_are_visible_before_they_are_resolved() -> None:
    results = probe.run_all(("default",))
    steps = results["default"]["stale_review_confirm"]["steps"]

    assert steps[0]["stale_visible"] == 0
    assert steps[1]["stale_visible"] == 3
    assert steps[-1]["stale_visible"] == 0


def test_the_compact_rendering_is_smaller_than_the_annotated_one() -> None:
    results = probe.run_all()
    annotated = results["default"]["growth"]["steps"][-1]["rendered_chars"]
    compact = results["lean"]["growth"]["steps"][-1]["rendered_chars"]

    assert compact < annotated


def test_the_terse_feedback_costs_less_than_the_detailed_one() -> None:
    results = probe.run_all()
    detailed = results["default"]["bad_proposals"]["rejection_chars"]
    terse = results["lean"]["bad_proposals"]["rejection_chars"]

    assert detailed > 0
    assert terse > 0
    assert terse < detailed


def test_the_bad_proposals_are_all_refused() -> None:
    results = probe.run_all(("default",))
    measurement = results["default"]["bad_proposals"]

    assert measurement["rejections"] == 8


def test_the_retry_loop_costs_one_refusal_and_two_attempts() -> None:
    results = probe.run_all(("default", "lean"))

    for profile in ("default", "lean"):
        measurement = results[profile]["retry_loop"]
        assert measurement["attempts"] == 2
        assert measurement["rejections"] == 1
        assert measurement["rejection_chars"] > 0
        assert measurement["entries_created"] == 1


def test_the_terse_feedback_costs_the_retry_loop_less() -> None:
    results = probe.run_all(("default", "lean"))

    detailed = results["default"]["retry_loop"]["rejection_chars"]
    terse = results["lean"]["retry_loop"]["rejection_chars"]

    assert terse < detailed


def test_the_cli_writes_the_results_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "PROBE_RESULTS.md"
    monkeypatch.setattr(probe, "RESULTS_PATH", target)

    probe.main()

    assert target.exists()
    assert "Probe results" in target.read_text(encoding="utf-8")
