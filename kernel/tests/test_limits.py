"""Guarantee: no module is over 400 lines and no function is over 40 lines.

The limits are the ones in AGENTS.md: modules under about 400 lines, functions under
about 40. They are checked here so that nothing can quietly grow past them.
"""

from __future__ import annotations

import ast
from pathlib import Path

import statekernel

MAX_MODULE_LINES = 400
MAX_FUNCTION_LINES = 40

SOURCE = Path(statekernel.__file__).parent


def _modules() -> list[Path]:
    return sorted(SOURCE.glob("*.py"))


def _functions(tree: ast.Module) -> list[tuple[int, str, int]]:
    found: list[tuple[int, str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            length = (node.end_lineno or node.lineno) - node.lineno + 1
            found.append((node.lineno, node.name, length))
    return found


def test_no_module_is_over_the_line_limit() -> None:
    for path in _modules():
        lines = len(path.read_text(encoding="utf-8").splitlines())
        assert lines <= MAX_MODULE_LINES, f"{path.name} has {lines} lines"


def test_no_function_is_over_the_line_limit() -> None:
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for line, name, length in _functions(tree):
            assert length <= MAX_FUNCTION_LINES, f"{path.name}:{line} {name} is {length} lines"
