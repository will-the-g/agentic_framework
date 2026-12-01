"""A small kernel for validated, event-sourced agent state.

Proposals are validated, applied atomically and logged. Replay rebuilds a node from
its genesis snapshot and its events alone.
"""

from .kinds import FACT, GOAL, TASK
from .models import (
    Entry,
    Event,
    Node,
    Operation,
    PolicyDecision,
    Proposal,
    PromptView,
    Rejection,
    VersionSummary,
    state_hash,
)
from .render import build_view, render
from .replay import replay
from .runtime import Runtime, attach_child, make_entry

__all__ = [
    "Entry",
    "Event",
    "FACT",
    "GOAL",
    "Node",
    "Operation",
    "PolicyDecision",
    "Proposal",
    "PromptView",
    "Rejection",
    "Runtime",
    "TASK",
    "VersionSummary",
    "attach_child",
    "build_view",
    "make_entry",
    "render",
    "replay",
    "state_hash",
]
