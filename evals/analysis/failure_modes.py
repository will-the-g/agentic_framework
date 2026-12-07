"""The failure modes of the model with the tool: by operation and by rule.

The kernel refuses a call for a handful of reasons, and each of them says
something different about the model and about the kernel. A call that arrives
with the wrong fields is the model's mistake; a call that the kernel refuses for
no good reason is a defect of the kernel, and it is fixed with a test.

The classification is a table of rules, so a rule that turns out to be a defect
of the kernel moves to the other side of it, and the file of the failure modes
says why.
"""

from __future__ import annotations

from typing import Any

MODEL_MISTAKES = (
    "invalid_fields",
    "missing_parameter",
    "invalid_parameter_type",
    "not_a_goal",
    "not_stale",
    "unknown_item",
    "invalid_operation",
)
KERNEL_DEFECTS = ()


def classify(rule: str) -> str:
    """How a refusal is read: a mistake of the model or a defect of the kernel."""
    if rule in KERNEL_DEFECTS:
        return "a defect of the kernel"
    return "a mistake of the model"


def taxonomy(
    rows: list[dict[str, Any]], conditions: tuple[str, ...] = ("k", "k-", "s")
) -> str:
    """The refusals of the kernel, by the operation and by the rule."""
    lines = [
        "| condition | the operation | the rule | the refusals | the share of the calls "
        "| how it is read |",
        "|---|---|---|---|---|---|",
    ]
    for condition in conditions:
        own = [row for row in rows if str(row.get("condition", "")) == condition]
        calls = sum(int(row.get("tool_calls", 0)) for row in own)
        counts: dict[tuple[str, str], int] = {}
        for row in own:
            flags = row.get("flags")
            for flag in flags if isinstance(flags, list) else []:
                if not flag.get("refused"):
                    continue
                key = (str(flag.get("operations", "")), str(flag.get("rule", "")))
                counts[key] = counts.get(key, 0) + 1
        if not counts:
            lines.append(f"| {condition} | (none) | (none) | 0 | 0.0% | |")
            continue
        for (operation, rule), count in sorted(counts.items(), key=lambda item: -item[1]):
            share = count / calls if calls else 0.0
            lines.append(
                f"| {condition} | {operation or '-'} | {rule or '-'} | {count} | "
                f"{share:.1%} | {classify(rule)} |"
            )
    lines.append("")
    return "\n".join(lines)
