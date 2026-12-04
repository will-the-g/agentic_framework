"""A small kernel for validated, event-sourced agent state.

Proposals are validated, applied atomically and logged. Replay rebuilds the node from
its genesis snapshot and its events alone. The text a model reads, the text it is
told when it is wrong, and the extra rules a host enforces are policies, grouped
into named profiles.
"""

from .help import operation_help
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
    ToolResult,
    VersionSummary,
    state_hash,
)
from .persistence import SCHEMA_VERSION, load_node, save_node
from .policies import (
    DEFAULT_PROFILE,
    LEAN_PROFILE,
    STRICT_PROFILE,
    Profile,
    annotated_render,
    compact_render,
    detailed_feedback,
    get_profile,
    provenance_validator,
    terse_feedback,
)
from .render import build_view, recent_versions, render, version_summary
from .replay import replay, verify
from .retry import GaveUp, RetryPolicy, propose_with_retries
from .runtime import Runtime, make_entry
from .tool_call import handle_update_state
from .tool_schema import build_tool_schema, build_tool_schemas

__all__ = [
    "DEFAULT_PROFILE",
    "Entry",
    "Event",
    "FACT",
    "GOAL",
    "GaveUp",
    "LEAN_PROFILE",
    "Node",
    "Operation",
    "PolicyDecision",
    "Profile",
    "PromptView",
    "Proposal",
    "Rejection",
    "RetryPolicy",
    "Runtime",
    "SCHEMA_VERSION",
    "STRICT_PROFILE",
    "TASK",
    "ToolReply",
    "ToolResult",
    "VersionSummary",
    "annotated_render",
    "build_tool_schema",
    "build_tool_schemas",
    "build_view",
    "compact_render",
    "detailed_feedback",
    "get_profile",
    "handle_update_state",
    "load_node",
    "make_entry",
    "operation_help",
    "propose_with_retries",
    "provenance_validator",
    "recent_versions",
    "render",
    "replay",
    "save_node",
    "state_hash",
    "terse_feedback",
    "verify",
    "version_summary",
]
