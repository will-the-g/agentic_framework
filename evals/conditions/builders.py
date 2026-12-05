"""The conditions, and the instruction block of each.

The conditions differ only in the state mechanism: the same domain tools, the same
events and the same limits. N has no state, T keeps notes, K keeps a kernel node
and C keeps the same node shown as a summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inspect_ai.model import ChatMessageSystem
from inspect_ai.solver import TaskState, solver

from conditions.loop import run_session

PROMPT_DIR = Path(__file__).resolve().parents[1] / "config" / "prompts"
CONDITIONS = ("n", "t", "p", "k", "k-", "s", "c")


def prompt_block(condition: str) -> str:
    """The instruction block of a condition."""
    return (PROMPT_DIR / f"{condition}.md").read_text(encoding="utf-8")


def make_solver(condition: str) -> Any:
    """The solver of a condition: the shared loop, with that condition's prompt."""
    return state_kernel(condition)


@solver
def state_kernel(condition: str) -> Any:
    """A solver of a condition: the shared loop, with that condition's prompt."""
    block = prompt_block(condition)

    async def solve(state: TaskState, generate: Any) -> TaskState:
        state.messages.insert(0, ChatMessageSystem(content=block))
        return await run_session(state, generate)

    return solve


@solver
def mixed_kernel() -> Any:
    """A solver of a queue: the condition of the sample decides the prompt.

    A queue interleaves the conditions, so that a run that is stopped holds the
    same share of every condition. The sample carries its condition.
    """

    async def solve(state: TaskState, generate: Any) -> TaskState:
        condition = str((state.metadata or {}).get("condition", "n"))
        state.messages.insert(0, ChatMessageSystem(content=prompt_block(condition)))
        return await run_session(state, generate)

    return solve
