"""Guarantee: an instance is a pure function of its template, kind and seed.

Guarantees guarded here:
- two generations give the same bytes and the same hash;
- the answer moves only where the change matters;
- nothing in the prompt or in a tool description reveals an event;
- the kinds that change nothing leave the answer alone.
"""

from __future__ import annotations

from conditions.builders import CONDITIONS, prompt_block
from config.study import load_study
from generator.grammar import KIND_IRRELEVANT, KIND_NONE, KINDS
from generator.instances import TEMPLATES, generate, spec_to_dict
from generator.library import split_names
from worlds.world import PLACE_TOOLS, READ_TOOLS


def test_the_study_runs_the_train_split_of_the_library() -> None:
    study = load_study().get("study", {})

    assert tuple(study.get("templates", [])) == split_names("train")
    assert tuple(study.get("validation_templates", [])) == split_names("validation")
    assert tuple(study.get("spare_templates", [])) == split_names("spare")


def test_two_generations_are_identical() -> None:
    for template in TEMPLATES:
        for kind in KINDS:
            first = generate(template, kind, 3)
            second = generate(template, kind, 3)
            assert first.hash == second.hash
            assert spec_to_dict(first.spec) == spec_to_dict(second.spec)
            assert first.oracle == second.oracle
            assert first.stale == second.stale


def test_different_seeds_give_different_tasks() -> None:
    hashes = {generate("trip_budget", "A", seed).hash for seed in range(1, 6)}

    assert len(hashes) == 5


def test_the_answer_moves_only_where_the_change_matters() -> None:
    for template in TEMPLATES:
        for kind in KINDS:
            instance = generate(template, kind, 3)
            if kind in (KIND_NONE, KIND_IRRELEVANT):
                assert instance.oracle == instance.stale
            else:
                assert instance.oracle != instance.stale


def test_nothing_in_the_prompt_reveals_an_event() -> None:
    for template in TEMPLATES:
        for kind in KINDS:
            instance = generate(template, kind, 3)
            texts = [instance.question] + [prompt_block(name) for name in CONDITIONS]
            texts.append(READ_TOOLS[template][1])
            texts.append(PLACE_TOOLS[template][1])
            for change in instance.spec.changes:
                for text in texts:
                    assert change.fact not in text
                    assert change.text not in text


def test_the_changes_arrive_after_the_model_has_room_to_act() -> None:
    for template in TEMPLATES:
        for kind in KINDS:
            instance = generate(template, kind, 3)
            for change in instance.spec.changes:
                assert change.turn >= instance.depth + 2
                assert change.turn <= 25 - instance.depth - 2
