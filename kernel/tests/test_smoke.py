"""Guarantee: a whole session runs end to end, under every profile, with no model.

One scripted session: the host proposes, the kernel refuses or accepts, the host
reads the refusal and tries again. Nothing here calls a model or the network.

Guarantees guarded here:
- a session runs under the default, the lean and the strict profile;
- aliases let one proposal add a goal, a task and facts that refer to them;
- the strict profile refuses a tool fact with no recorded tool result, and the
  other profiles do not;
- the retry loop recovers from one refusal and the breaker stops a second one;
- a fact that others depend on goes stale, the marker says so, a confirm clears
  it and a rewrite supersedes the fact;
- the help text is the same on every call and names every operation used;
- the node saves, loads and carries on, and the log verifies;
- the rendered text of the final state is the same on two runs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from conftest import FakeClock
from statekernel import (
    Entry,
    GaveUp,
    Node,
    Operation,
    Proposal,
    Rejection,
    Runtime,
    get_profile,
    load_node,
    operation_help,
    propose_with_retries,
    replay,
    save_node,
    verify,
)

PROFILES = ("default", "lean", "strict")


class Script:
    """A scripted proposer: it plays the proposals it was given, in order."""

    def __init__(self, *proposals: Proposal) -> None:
        self._proposals = list(proposals)
        self.seen: list[Rejection | None] = []

    def __call__(self, rejection: Rejection | None) -> Proposal:
        self.seen.append(rejection)
        return self._proposals[len(self.seen) - 1]


def _proposal(proposal_id: str, *operations: Operation) -> Proposal:
    """A proposal from the host."""
    author = "tool" if any(op.type.startswith("record_tool_") for op in operations) else "model"
    return Proposal(proposal_id=proposal_id, operations=list(operations), author=author)


def _add_entry(kind: str, fields: dict[str, Any], **extra: Any) -> Operation:
    """An operation that adds an entry."""
    parameters: dict[str, Any] = {"kind": kind, "fields": fields}
    parameters.update(extra)
    return Operation(type="add_entry", parameters=parameters)


def _entry_with_type(node: Node, field_type: str) -> Entry:
    """The valid entry whose field holds the given type."""
    matches = [
        entry
        for entry in node.entries.values()
        if entry.fields.get("type") == field_type and entry.validity == "valid"
    ]
    assert len(matches) == 1, f"expected one entry of type {field_type}"
    return matches[0]


def _tool_event_id(rendered: str, tool_name: str) -> str:
    """The id of a recorded tool result, read from the rendered text."""
    for line in rendered.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0].startswith("ev_") and parts[1] == tool_name:
            return parts[0]
    raise AssertionError(f"no tool result for {tool_name} in the rendered text")


def _types_of(*proposals: Proposal) -> list[str]:
    """The operation types of the proposals."""
    return [operation.type for proposal in proposals for operation in proposal.operations]


def _session(profile: str) -> dict[str, Any]:
    """One scripted session under a profile."""
    runtime = Runtime(Node(partition_id="root"), clock=FakeClock(), profile=get_profile(profile))
    used: list[str] = []
    snapshots: dict[int, dict] = {0: runtime.node.model_dump(mode="json")}

    def apply(proposal: Proposal) -> None:
        runtime.apply_proposal(proposal)
        snapshots[runtime.node.version] = runtime.node.model_dump(mode="json")

    apply(
        _proposal(
            "aliases",
            _add_entry(
                "goal",
                {"description": "Ship the kernel", "priority": "high"},
                ref="goal",
            ),
            _add_entry(
                "fact",
                {"type": "base", "value": "a value", "source": "user"},
                ref="base",
            ),
            _add_entry(
                "task",
                {
                    "goal_id": {"ref": "goal"},
                    "description": "Write the notes",
                    "assigned_to": "planner",
                },
                ref="task",
            ),
            _add_entry(
                "fact",
                {"type": "dependent", "value": "derived", "source": "model"},
                depends_on=[{"ref": "base"}],
                ref="dependent",
            ),
        )
    )

    unknown = _proposal(
        "unknown",
        Operation(type="update_entry", parameters={"id": 404, "fields": {"value": "v"}}),
    )
    fixed = _proposal(
        "fixed",
        _add_entry("fact", {"type": "extra", "value": "v", "source": "model"}),
    )
    script = Script(unknown, fixed)
    propose_with_retries(runtime, script)
    used.extend(_types_of(unknown, fixed))

    breaker = "none"
    try:
        propose_with_retries(runtime, Script(unknown, unknown))
    except GaveUp as error:
        breaker = error.reason
    used.extend(_types_of(unknown))

    apply(
        _proposal(
            "tool",
            Operation(
                type="record_tool_request",
                parameters={"tool_name": "search", "parameters": {"q": "kernel"}},
            ),
            Operation(
                type="record_tool_result",
                parameters={
                    "tool_name": "search",
                    "parameters": {"q": "kernel"},
                    "status": "completed",
                    "output": {"hits": 2},
                },
            ),
        )
    )
    tool_event = _tool_event_id(runtime.render_prompt(), "search")
    apply(
        _proposal(
            "tool_fact",
            _add_entry(
                "fact",
                {"type": "found", "value": 2, "source": "tool", "tool_event": tool_event},
            ),
        )
    )
    unsourced = "accepted"
    try:
        apply(
            _proposal(
                "tool_fact_unsourced",
                _add_entry("fact", {"type": "unsourced", "value": 3, "source": "tool"}),
            )
        )
    except Rejection as error:
        unsourced = error.rule

    base = _entry_with_type(runtime.node, "base")
    apply(
        _proposal(
            "update_base",
            Operation(
                type="update_entry",
                parameters={"id": base.id, "fields": {"value": "a newer value"}},
            ),
        )
    )
    dependent = _entry_with_type(runtime.node, "dependent")
    stale = dependent.stale
    marker = "[stale: depends on ID 2 (superseded)]" in runtime.render_prompt()
    apply(_proposal("confirm", Operation(type="confirm_entry", parameters={"id": dependent.id})))
    confirmed = not runtime.node.entries[dependent.id].stale
    base = _entry_with_type(runtime.node, "base")
    apply(
        _proposal(
            "rewrite",
            Operation(
                type="update_entry",
                parameters={"id": base.id, "fields": {"value": "newer still"}},
            ),
        )
    )
    rewritten = _entry_with_type(runtime.node, "base").supersedes is not None

    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "node.json"
        save_node(runtime.node, target)
        loaded = load_node(target)
        carried = Runtime.from_node(loaded, clock=FakeClock(), profile=get_profile(profile))
        carried.apply_proposal(
            _proposal(
                "after_load",
                _add_entry("fact", {"type": "last", "value": "v", "source": "model"}),
            )
        )
        final = carried.node
        snapshots[final.version] = final.model_dump(mode="json")
        rendered = carried.render_prompt()

    return {
        "profile": profile,
        "used": used,
        "attempts": len(script.seen),
        "feedback": script.seen[1].feedback if script.seen[1] is not None else "",
        "breaker": breaker,
        "unsourced": unsourced,
        "stale": stale,
        "marker": marker,
        "confirmed": confirmed,
        "rewritten": rewritten,
        "verify": verify(final),
        "ids_unique": len({entry.id for entry in final.entries.values()}) == len(final.entries),
        "replay": all(
            replay(final, version).model_dump(mode="json") == expected
            for version, expected in snapshots.items()
        ),
        "rendered": rendered,
    }


def test_the_session_runs_under_every_profile() -> None:
    for profile in PROFILES:
        result = _session(profile)
        assert result["attempts"] == 2
        assert result["feedback"]
        assert result["breaker"] == "repeated_rejection"
        assert result["stale"] is True
        assert result["marker"] is True
        assert result["confirmed"] is True
        assert result["rewritten"] is True
        assert result["verify"] == []
        assert result["ids_unique"] is True
        assert result["replay"] is True


def test_the_strict_profile_refuses_an_unsourced_tool_fact() -> None:
    assert _session("strict")["unsourced"] == "tool_source_unrecorded"


def test_the_other_profiles_accept_an_unsourced_tool_fact() -> None:
    assert _session("default")["unsourced"] == "accepted"
    assert _session("lean")["unsourced"] == "accepted"


def test_the_help_text_is_deterministic_and_names_every_operation_used() -> None:
    result = _session("default")

    assert operation_help() == operation_help()
    for operation in result["used"]:
        assert operation in operation_help()


def test_the_rendered_text_of_the_final_state_is_the_same_on_two_runs() -> None:
    first = _session("default")
    second = _session("default")

    assert first["rendered"] == second["rendered"]
