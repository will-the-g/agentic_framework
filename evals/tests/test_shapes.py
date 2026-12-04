"""Guarantee: the harness offers the tools of the shape the study names.

Guarantees guarded here:
- the flat, the shared and the typed shape give one state tool, the split shape
  one per operation;
- S and K- use the same shape as K, so their signature and their display match;
- the tools of the split shape carry the operation in their name.
"""

from __future__ import annotations

from statekernel.parameters import MODEL_OPERATIONS

from conditions.state import KernelState, PlainState
from config.study import tool_shape


def _tools(state: object, shape: str) -> list[str]:
    """The names of the tools a state offers in a shape."""
    import os

    from conditions.state import Flags

    os.environ["STATEKERNEL_TOOL_SHAPE"] = shape
    try:
        return [tool.name for tool in state.tools(Flags())]  # type: ignore[attr-defined]
    finally:
        os.environ.pop("STATEKERNEL_TOOL_SHAPE", None)


def test_the_flat_shape_gives_one_state_tool() -> None:
    assert _tools(KernelState(), "flat") == ["update_state"]


def test_the_typed_shape_gives_one_state_tool() -> None:
    assert _tools(KernelState(), "typed") == ["update_state"]


def test_the_shared_shape_gives_one_state_tool() -> None:
    assert _tools(KernelState(), "shared") == ["update_state"]


def test_the_split_shape_gives_one_tool_per_operation() -> None:
    names = _tools(KernelState(), "split")

    assert names == sorted(MODEL_OPERATIONS)


def test_s_and_k_use_the_same_shape() -> None:
    for shape in ("flat", "shared", "typed", "split"):
        assert _tools(PlainState(), shape) == _tools(KernelState(), shape)


def test_the_study_names_a_shape() -> None:
    assert tool_shape() in ("flat", "shared", "typed", "split")
