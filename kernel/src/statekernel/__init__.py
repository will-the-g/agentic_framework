"""A small kernel for validated, event-sourced agent state.

Proposals are validated, applied atomically and logged. Replay rebuilds the node from
its genesis snapshot and its events alone. The text a model reads, the text it is
told when it is wrong, and the extra rules a host enforces are policies, grouped
into named profiles.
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
from .policies import (
    DEFAULT_PROFILE,
    LEAN_PROFILE,
    Profile,
    annotated_render,
    compact_render,
    detailed_feedback,
    get_profile,
    terse_feedback,
)
from .render import build_view, recent_versions, render, version_summary
from .replay import replay, verify
from .runtime import Runtime, make_entry

__all__ = [
    "DEFAULT_PROFILE",
    "Entry",
    "Event",
    "FACT",
    "GOAL",
    "LEAN_PROFILE",
    "Node",
    "Operation",
    "PolicyDecision",
    "Profile",
    "PromptView",
    "Proposal",
    "Rejection",
    "Runtime",
    "TASK",
    "VersionSummary",
    "annotated_render",
    "build_view",
    "compact_render",
    "detailed_feedback",
    "get_profile",
    "make_entry",
    "recent_versions",
    "render",
    "replay",
    "state_hash",
    "terse_feedback",
    "verify",
    "version_summary",
]
