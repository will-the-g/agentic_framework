"""Offline: the failures of a run, and what caused them.

The grader says a trial failed. This says why: the model used a value the change
made wrong, it did not recompute a value that depends on the change, it read the
task differently, it did the arithmetic wrong, it handed in the wrong shape, it
misused a tool, it gave up, a guard cut it, or the task and the grader are wrong
about it.

The evidence is the transcript of the trial and the spec of its task: the answer
the model handed in, the answer the world should hold, the answer before the
change, the answers a partial use of the change would give, and the quantities
the facts of the task hold. A cause is named when one of those quantities is the
one the model handed in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from analysis.exporter import logs_in
from analysis.readings import derived_answers, readings, stale_answers
from generator.grammar import changed_values, fact_values
from generator.instances import spec_from_dict

STALE = "a stale value was used"
DERIVED = "a derived value was not recomputed"
MISREAD = "the task was read differently"
ARITHMETIC = "the arithmetic is wrong"
FORMAT = "the answer had the wrong shape"
TOOL = "a tool was misused"
GAVE_UP = "the model gave up or answered nothing"
GUARD = "a guard cut the trial"
ARTIFACT = "the grader or the task is wrong"

CAUSES = (STALE, DERIVED, MISREAD, ARITHMETIC, FORMAT, TOOL, GAVE_UP, GUARD, ARTIFACT)
TOLERANCE = 0.01


@dataclass
class Failure:
    """One failed trial, and the evidence about why it failed."""

    trial: str
    condition: str
    template: str
    kind: str
    depth: int
    cause: str
    detail: str
    answer: dict[str, float] | None = None
    oracle: dict[str, float] = field(default_factory=dict)
    stale: dict[str, float] = field(default_factory=dict)
    world_ok: bool = True
    guard: str = ""
    spec: Any = None
    calls: list[str] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    reasoning: str = ""

    @property
    def value(self) -> float | None:
        """The value the model handed in."""
        return None if self.answer is None else float(self.answer.get("value", 0.0))


def failures_of(path: Path, kinds: tuple[str, ...] = ("A", "B", "C")) -> list[Failure]:
    """The failed trials of a run, with the evidence about each of them."""
    found: list[Failure] = []
    for log in _logs_of(path):
        for sample in log.samples or []:
            failure = _failure_of(sample)
            if failure is not None and failure.kind in kinds:
                found.append(failure)
    return found


def _logs_of(path: Path) -> list[Any]:
    """The logs of a run, from every chunk of it."""
    logs: list[Any] = []
    for chunk in sorted(path.glob("chunk-*")):
        logs.extend(logs_in(chunk))
    logs.extend(logs_in(path))
    return logs


def _failure_of(sample: Any) -> Failure | None:
    """The failure of a trial, or nothing when the trial succeeded."""
    metadata = dict(sample.metadata or {})
    grader = (sample.scores or {}).get("grader")
    scores = dict(getattr(grader, "value", {}) or {})
    if int(scores.get("success", 0)):
        return None
    spec = spec_from_dict(dict(metadata.get("spec", {})))
    answer = _submission_of(sample)
    failure = Failure(
        trial=str(sample.id),
        condition=str(metadata.get("condition", "")),
        template=str(metadata.get("template", "")),
        kind=str(metadata.get("kind", "")),
        depth=int(metadata.get("depth", 0)),
        cause=ARITHMETIC,
        detail="",
        answer=answer,
        oracle=dict(metadata.get("oracle", {})),
        stale=dict(metadata.get("stale", {})),
        world_ok=dict((sample.store or {}).get("world", {}))
        == dict(metadata.get("world", {})),
        guard=_guard_of(sample),
        spec=spec,
        calls=_calls_of(sample),
        refusals=_refusals_of(sample),
        reasoning=_reasoning_of(sample),
    )
    failure.cause, failure.detail = _classify(failure, spec)
    return failure


def _value_of(failure: Failure) -> float:
    """The value the model handed in, or zero when it handed in nothing."""
    return failure.value or 0.0


def _classify(failure: Failure, spec: Any) -> tuple[str, str]:
    """The cause of a failure, read off the evidence.

    The value comes first: it is what the task asks for. A value that is right
    is not a stale value and not a misreading, whatever else the trial got
    wrong, so the stale and the derived readings are only consulted when the
    value is wrong.
    """
    if failure.guard:
        return GUARD, failure.guard
    if failure.answer is None:
        return GAVE_UP, "the model handed in no answer"
    if set(failure.answer) != set(failure.oracle):
        return FORMAT, f"the answer held {sorted(failure.answer)}, not {sorted(failure.oracle)}"
    old = fact_values(spec)
    new = changed_values(spec)
    value = _value_of(failure)
    if not _holds(value, failure.oracle):
        stale = _stale_cause(failure, spec, old, new, value)
        if stale is not None:
            return stale
        other = _matched(value, readings(spec, new))
        if other is not None:
            return MISREAD, f"the answer was {other}"
        return ARITHMETIC, "the value is neither the answer nor the value before the change"
    count = _count_cause(failure, spec, new)
    if count is not None:
        return count
    if not failure.world_ok:
        return TOOL, "the answer was right and the world was not left as the task wants"
    return ARITHMETIC, "the answer was right and nothing else was wrong"


def _stale_cause(
    failure: Failure, spec: Any, old: dict[str, float], new: dict[str, float], value: float
) -> tuple[str, str] | None:
    """The cause of a failure that used a value the change made wrong."""
    if _holds(value, failure.stale):
        return STALE, "the answer held the value from before the change"
    partial = _matched(value, stale_answers(spec, old, new))
    if partial is not None:
        return STALE, f"the answer was {partial}"
    derived = _matched(value, derived_answers(spec, old, new))
    if derived is not None:
        return DERIVED, f"the answer was {derived}"
    return None


def _count_cause(failure: Failure, spec: Any, new: dict[str, float]) -> tuple[str, str] | None:
    """The cause of a failure whose value was right and whose count was wrong."""
    answer = failure.answer or {}
    count = float(answer.get("count", 0.0))
    if abs(count - float(failure.oracle.get("count", 0.0))) <= TOLERANCE:
        return None
    for name, value in _counts_of(spec).items():
        if abs(count - value) <= TOLERANCE:
            return MISREAD, f"the count was {name}"
    return ARITHMETIC, "the count was wrong"


def _counts_of(spec: Any) -> dict[str, float]:
    """The counts the facts of a task hold, by the group they come from."""
    from generator.library import library

    groups = library()[spec.template].facts
    out: dict[str, float] = {}
    for group in groups:
        names = []
        for fact in spec.facts:
            prefix = group.name.split("{")[0]
            if group.per_item and fact.name.startswith(prefix):
                names.append(fact.name)
            elif not group.per_item and fact.name == group.name.format(n=1):
                names.append(fact.name)
        if names:
            out[f"the number of {group.name.split('_')[0]}s"] = float(len(names))
    return out


def _matched(value: float, candidates: dict[str, float]) -> str | None:
    """The name of the candidate the value is, when it is one of them."""
    for name, candidate in candidates.items():
        if abs(value - candidate) <= TOLERANCE:
            return name
    return None


def _holds(value: float, other: dict[str, float] | None) -> bool:
    """True when the value the model handed in is the value of `other`."""
    if not other or "value" not in other:
        return False
    return abs(value - float(other["value"])) <= TOLERANCE


def _submission_of(sample: Any) -> dict[str, float] | None:
    """The answer the model handed in."""
    for message in reversed(sample.messages or []):
        for call in getattr(message, "tool_calls", None) or []:
            if call.function != "submit":
                continue
            raw = call.arguments.get("answer") if isinstance(call.arguments, dict) else None
            if isinstance(raw, str):
                try:
                    return {str(k): float(v) for k, v in json.loads(raw).items()}
                except (ValueError, TypeError):
                    return None
            if isinstance(raw, dict):
                try:
                    return {str(k): float(v) for k, v in raw.items()}
                except (ValueError, TypeError):
                    return None
    return None


def _calls_of(sample: Any) -> list[str]:
    """The tool calls the trial made."""
    calls: list[str] = []
    for message in sample.messages or []:
        for call in getattr(message, "tool_calls", None) or []:
            calls.append(call.function)
    return calls


def _guard_of(sample: Any) -> str:
    """The runaway guard that cut the trial, if one did."""
    limit = getattr(sample, "limit", None)
    if limit is None:
        return ""
    return str(getattr(limit, "type", "guard"))


def _refusals_of(sample: Any) -> list[str]:
    """The calls the kernel refused, and why."""
    refused: list[str] = []
    for message in sample.messages or []:
        content = str(getattr(message, "content", "") or "")
        if content.startswith("Refused:"):
            rule = content.split(" rule=")[1].split()[0] if " rule=" in content else content
            refused.append(rule)
    return refused


def _reasoning_of(sample: Any) -> str:
    """The last thing the model thought, as text."""
    for message in reversed(sample.messages or []):
        if getattr(message, "role", "") != "assistant":
            continue
        text = _text_of(message)
        if text.strip():
            return text.strip()
    return ""


def _text_of(message: Any) -> str:
    """The text of a message, with its reasoning."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content or []:
        reasoning = getattr(item, "reasoning", None)
        if isinstance(reasoning, str) and reasoning.strip():
            parts.append(reasoning)
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text)
    return "\n".join(parts)


def taxonomy(failures: list[Failure]) -> str:
    """The taxonomy of the failures: the counts per cause per condition."""
    lines = [
        "| condition | " + " | ".join(cause for cause in CAUSES) + " | the trials |",
        "|---" * (len(CAUSES) + 2) + "|",
    ]
    for condition in sorted({failure.condition for failure in failures}):
        own = [failure for failure in failures if failure.condition == condition]
        counts = _counts(own)
        cells = [str(counts.get(cause, 0)) for cause in CAUSES]
        lines.append(f"| {condition} | " + " | ".join(cells) + f" | {len(own)} |")
    total = _counts(failures)
    lines.append(
        "| all | "
        + " | ".join(str(total.get(cause, 0)) for cause in CAUSES)
        + f" | {len(failures)} |"
    )
    lines.append("")
    return "\n".join(lines)


def _counts(failures: list[Failure]) -> dict[str, int]:
    """The number of failures per cause."""
    counts: dict[str, int] = {}
    for failure in failures:
        counts[failure.cause] = counts.get(failure.cause, 0) + 1
    return counts


def examples(failures: list[Failure], per_cause: int = 3) -> str:
    """The examples of every cause: the trials that show it."""
    lines: list[str] = []
    for cause in CAUSES:
        own = [failure for failure in failures if failure.cause == cause]
        if not own:
            continue
        lines.append(f"### {cause}")
        lines.append("")
        for failure in own[:per_cause]:
            lines.append(
                f"- `{failure.trial}` ({failure.template} {failure.kind}, {failure.condition}): "
                f"{failure.detail}"
            )
        lines.append("")
    return "\n".join(lines)
