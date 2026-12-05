"""Guarantee: the expected answers are computed twice, by two implementations.

Guarantees guarded here:
- the oracle of every task agrees with the golden answer and the golden world;
- the golden answers are not computed by the evaluator of the grammar;
- every template of the library has golden data.
"""

from __future__ import annotations

import ast
import json
from typing import Any

import pytest

from generator.golden import GOLDEN_PATH
from generator.instances import generate
from generator.library import template_names

GOLDEN_SOURCE = GOLDEN_PATH.with_suffix(".py")

# The evaluator of the grammar, and the answers the harness keeps: the golden
# answers are computed from the facts and the question alone.
FORBIDDEN = frozenset(
    {
        "evaluate",
        "answer",
        "answer_from",
        "fact_values",
        "changed_values",
        "world_state",
        "chain",
        "oracle",
        "stale",
        "oracle_world",
        "stale_world",
    }
)

ROWS: list[dict[str, Any]] = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "row", ROWS, ids=lambda row: f"{row['template']}-{row['kind']}-{row['seed']}"
)
def test_the_oracle_agrees_with_the_golden_answer(row: dict[str, Any]) -> None:
    instance = generate(row["template"], row["kind"], row["seed"])

    assert instance.oracle == row["answer"]
    assert instance.oracle_world == row["world"]


def test_the_golden_answers_do_not_come_from_the_evaluator() -> None:
    tree = ast.parse(GOLDEN_SOURCE.read_text(encoding="utf-8"))
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.alias):
            used.add(node.asname or node.name)

    assert not used & FORBIDDEN


def test_every_template_of_the_library_is_in_the_golden_data() -> None:
    golden = {str(row["template"]) for row in ROWS}

    assert set(template_names()) <= golden
