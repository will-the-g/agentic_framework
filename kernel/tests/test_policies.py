"""Guarantee: policies move named axes; the kernel does not move at all.

Guarantees guarded here:
- the default profile renders byte-identically to the kernel's own rendering;
- the lean profile renders shorter but keeps the stale marker and hides the same
  entries;
- terse feedback names the rule and the field and drops the expected value;
- a validator refuses in the policy stage and the refusal reaches the caller;
- both profiles produce the same state and the same event log;
- the import graph stays one-way and the kernel core does not know about policies.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import statekernel
from conftest import FakeClock
from statekernel import (
    DEFAULT_PROFILE,
    LEAN_PROFILE,
    Node,
    Operation,
    Profile,
    Proposal,
    Rejection,
    Runtime,
    annotated_render,
    build_view,
    detailed_feedback,
    render,
    terse_feedback,
)

ALLOWED_IMPORTS = {
    "models": set(),
    "kinds": {"models"},
    "refs": {"models", "kinds"},
    "render": {"models", "kinds"},
    "policies": {"models", "kinds", "render"},
    "parameters": {"models", "kinds", "refs"},
    "help": {"models", "kinds", "parameters"},
    "references": {"models", "kinds", "refs", "parameters"},
    "scenarios": {"models", "kinds", "policies", "render", "runtime", "retry"},
    "ops": {"models", "kinds"},
    "semantics": {"models", "kinds", "references"},
    "validation": {"models", "kinds", "refs", "semantics", "parameters"},
    "runtime": {
        "models",
        "kinds",
        "refs",
        "validation",
        "policies",
        "ops",
        "references",
    },
    "replay": {"models", "ops"},
    "persistence": {"models", "replay"},
    "retry": {"models", "runtime"},
    "tool_schema": {"help", "kinds", "models", "parameters", "tool_parameters"},
    "tool_parameters": {"kinds", "parameters"},
    "tool_call": {"models", "help", "parameters", "runtime"},
    "probe": {"models", "kinds", "policies", "render", "runtime", "scenarios"},
}

KERNEL_CORE = (
    "models",
    "kinds",
    "refs",
    "validation",
    "render",
    "replay",
    "ops",
    "semantics",
    "parameters",
    "references",
    "help",
    "persistence",
    "retry",
)


def _internal_imports() -> dict[str, set[str]]:
    """The modules each source file imports from inside the package."""
    package = Path(statekernel.__file__).parent
    edges: dict[str, set[str]] = {}
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                names.add(node.module)
        edges[path.stem] = names
    return edges


def _stale_state(runtime: Runtime) -> None:
    runtime.apply_proposal(
        Proposal(
            proposal_id="p1",
            operations=[Operation(type="link", parameters={"id": 3, "depends_on": [2]})],
        )
    )
    runtime.apply_proposal(
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(
                    type="update_entry", parameters={"id": 2, "fields": {"value": "a newer value"}}
                )
            ],
        )
    )


def test_the_default_profile_renders_exactly_as_the_kernel_render(runtime: Runtime) -> None:
    _stale_state(runtime)

    assert runtime.profile is DEFAULT_PROFILE
    assert runtime.render_prompt() == render(build_view(runtime.node))
    assert runtime.render_prompt() == annotated_render(runtime.node)


def test_the_lean_profile_renders_shorter_with_the_same_information(seeded_node) -> None:
    runtime = Runtime(seeded_node, clock=FakeClock(), profile=LEAN_PROFILE)
    _stale_state(runtime)

    lean_text = runtime.render_prompt()
    annotated_text = annotated_render(runtime.node)

    assert len(lean_text) < len(annotated_text)
    assert "[stale: depends on ID 2 (superseded)]" in lean_text
    assert "[stale: depends on ID 2 (superseded)]" in annotated_text
    assert "Audience is small" not in lean_text


def test_both_profiles_hide_superseded_and_retracted_entries(seeded_node) -> None:
    runtime = Runtime(seeded_node, clock=FakeClock(), profile=LEAN_PROFILE)
    _stale_state(runtime)
    runtime.apply_proposal(
        Proposal(
            proposal_id="p3",
            operations=[
                Operation(type="retract_entry", parameters={"id": 1, "reason": "not needed"})
            ],
        )
    )

    lean_text = runtime.render_prompt()
    annotated_text = annotated_render(runtime.node)

    assert "Prepare a launch brief" not in lean_text
    assert "Prepare a launch brief" not in annotated_text
    assert "Draft the brief" in lean_text


def test_terse_feedback_names_the_rule_and_the_field_only(seeded_node) -> None:
    runtime = Runtime(seeded_node, clock=FakeClock(), profile=LEAN_PROFILE)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 404, "fields": {"priority": "low"}}
                    )
                ],
            )
        )

    feedback = error.value.feedback
    assert feedback is not None
    assert "unknown_entry" in feedback
    assert "id" in feedback
    assert error.value.expected is not None
    assert error.value.expected not in feedback


def test_detailed_feedback_carries_the_message_and_the_expected_value(seeded_node) -> None:
    runtime = Runtime(seeded_node, clock=FakeClock())

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="update_entry", parameters={"id": 404, "fields": {"priority": "low"}}
                    )
                ],
            )
        )

    feedback = error.value.feedback
    assert feedback is not None
    assert error.value.message in feedback
    assert error.value.expected is not None
    assert error.value.expected in feedback
    assert detailed_feedback(error.value) == feedback


def test_terse_feedback_is_shorter_than_detailed_feedback(seeded_node) -> None:
    rejection = Rejection(
        "references", "unknown_entry", "entry 404 does not exist", field="id", expected="an id"
    )
    assert len(terse_feedback(rejection)) < len(detailed_feedback(rejection))


def test_a_validator_refuses_in_the_policy_stage(seeded_node) -> None:
    def refuse(_node: Node, _proposal: Proposal) -> Rejection:
        return Rejection(
            "semantics", "too_many_goals", "no more goals", field="kind", expected="none"
        )

    profile = Profile("strict", annotated_render, detailed_feedback, (refuse,))
    runtime = Runtime(seeded_node, clock=FakeClock(), profile=profile)

    with pytest.raises(Rejection) as error:
        runtime.apply_proposal(
            Proposal(
                proposal_id="p1",
                operations=[
                    Operation(
                        type="add_entry",
                        parameters={
                            "kind": "goal",
                            "fields": {"description": "G", "priority": "high"},
                        },
                    )
                ],
            )
        )

    assert error.value.stage == "policy"
    assert error.value.rule == "too_many_goals"
    assert runtime.node.version == 0
    assert runtime.node.events == []


def test_both_profiles_produce_the_same_state_and_log(seeded_node) -> None:
    default = Runtime(seeded_node, clock=FakeClock())
    lean = Runtime(seeded_node, clock=FakeClock(), profile=LEAN_PROFILE)
    proposals = [
        Proposal(
            proposal_id="p1",
            operations=[
                Operation(
                    type="add_entry",
                    parameters={
                        "kind": "fact",
                        "fields": {"type": "m", "value": "v", "source": "model"},
                    },
                )
            ],
        ),
        Proposal(
            proposal_id="p2",
            operations=[
                Operation(type="update_entry", parameters={"id": 3, "fields": {"status": "done"}})
            ],
        ),
    ]

    for proposal in proposals:
        default.apply_proposal(proposal)
        lean.apply_proposal(proposal)

    assert default.node.model_dump(mode="json") == lean.node.model_dump(mode="json")
    assert default.render_prompt() != lean.render_prompt()


def test_the_import_graph_is_one_way() -> None:
    edges = _internal_imports()
    for module, imports in edges.items():
        assert imports <= ALLOWED_IMPORTS.get(module, imports), (
            f"{module} imports {imports - ALLOWED_IMPORTS.get(module, imports)}"
        )


def test_the_kernel_core_does_not_depend_on_policies() -> None:
    edges = _internal_imports()
    for module in KERNEL_CORE:
        assert "policies" not in edges[module]


def test_only_the_entry_points_import_the_runtime() -> None:
    """Only the entry points, the retry loop, the tool and the probe reach the runtime."""
    edges = _internal_imports()
    for module, imports in edges.items():
        if module in ("__init__", "probe", "scenarios", "retry", "tool_call"):
            continue
        assert "runtime" not in imports, f"{module} imports runtime"
