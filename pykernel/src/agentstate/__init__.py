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
    PromptView,
    Proposal,
    Rejection,
    VersionSummary,
    state_hash,
)
from .render import build_view, recent_versions, render, version_summary
from .replay import replay
from .runtime import Runtime, attach_child, list_partitions, make_entry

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
    "list_partitions",
    "make_entry",
    "recent_versions",
    "render",
    "replay",
    "state_hash",
    "version_summary",
]
