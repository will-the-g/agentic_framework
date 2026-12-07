"""The long track, read back from the logs of a run that is over.

The long track asks whether a model keeps using a value that has changed. The
harness can only ask it when the change arrives late enough: after the old value
has left the window, and after the history has grown by more than a window
length. This module reads a stored transcript back and says what happened: the
turns, the size of the history at each turn against the window, when the changed
value was first used, when the event fired, and whether the old value ever left
the view.

The replay rebuilds the window at every turn from the messages the provider was
sent, so it says what the model could see and not what the log holds.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from analysis.exporter import logs_in

CHANGE_MARK = " is now "
WINDOW_MESSAGES = 12


@dataclass(frozen=True)
class Turn:
    """One turn of a trial: the history the model saw and how big it was."""

    turn: int
    messages: int
    tokens: int
    window_messages: int
    window_tokens: int
    has_value: bool


@dataclass(frozen=True)
class Replay:
    """What a trial of the long track did, read back from its log."""

    trial: str
    condition: str
    template: str
    kind: str
    fact: str
    old_value: float
    new_value: float
    window: int
    turns: tuple[Turn, ...] = ()
    first_use: int = 0
    first_use_tokens: int = 0
    event_turn: int = 0
    out_of_view: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def turns_count(self) -> int:
        """How many turns the trial made."""
        return len(self.turns)

    @property
    def fired(self) -> bool:
        """True when the change reached the model."""
        return self.event_turn > 0


def replay(sample: Any, window: int = WINDOW_MESSAGES) -> Replay:
    """What one trial of the long track did, read back from its log."""
    sample = _resolved(sample)
    metadata = dict(sample.metadata or {})
    spec = dict(metadata.get("spec") or {})
    changes = list(spec.get("changes") or [])
    change = changes[0] if changes else {}
    fact = str(change.get("fact", ""))
    new_value = float(change.get("value", 0.0))
    facts = {str(row.get("name")): float(row.get("value", 0.0)) for row in spec.get("facts") or []}
    old_value = facts.get(fact, new_value)
    turns = _turns(sample, window, old_value)
    first = next((turn for turn in turns if turn.has_value), None)
    event = _event_turn(turns, sample, change)
    out = _out_of_view(turns, old_value)
    notes: list[str] = []
    if not turns:
        notes.append("the trial made no model call")
    if first is None:
        notes.append("the changed value was never in view")
    if not event:
        notes.append("the change never reached the model")
    if out == 0:
        notes.append("the old value never left the view")
    return Replay(
        trial=str(sample.id),
        condition=str(metadata.get("condition", "")),
        template=str(metadata.get("template", "")),
        kind=str(metadata.get("kind", "")),
        fact=fact,
        old_value=old_value,
        new_value=new_value,
        window=window,
        turns=tuple(turns),
        first_use=first.turn if first else 0,
        first_use_tokens=first.tokens if first else 0,
        event_turn=event,
        out_of_view=out,
        notes=tuple(notes),
    )


def replays(log_path: Path, window: int = WINDOW_MESSAGES) -> list[Replay]:
    """What every trial of a long-track run did, read back from its logs."""
    found: list[Replay] = []
    for log in _logs(log_path):
        for sample in log.samples or []:
            found.append(replay(sample, window))
    return found


def _logs(log_path: Path) -> list[Any]:
    """The logs of a run, from every chunk of it."""
    found: list[Any] = []
    for chunk in sorted(log_path.glob("chunk-*")):
        found.extend(logs_in(chunk))
    found.extend(logs_in(log_path))
    return found


def report(log_path: Path, window: int = WINDOW_MESSAGES) -> str:
    """The long track of a run, as a table and as the turns of every trial."""
    lines = [
        "| trial | condition | turns | first use | event | old value out of view |",
        "|---|---|---|---|---|---|",
    ]
    for item in replays(log_path, window):
        lines.append(
            f"| {item.trial} | {item.condition} | {item.turns_count} | "
            f"{_when(item.first_use)} | {_when(item.event_turn)} | {_when(item.out_of_view)} |"
        )
    lines.append("")
    for item in replays(log_path, window):
        lines.extend(_turns_of(item))
        lines.append("")
    return "\n".join(lines)


def _turns_of(item: Replay) -> list[str]:
    """The turns of one trial: the size of the history against the window."""
    lines = [
        f"### {item.trial} ({item.condition}, {item.template}, {item.kind})",
        "",
        f"The change of {item.fact} from {item.old_value} to {item.new_value}.",
        "",
        "| turn | messages | tokens | messages in the window | tokens in the window "
        "| old value in view |",
        "|---|---|---|---|---|---|",
    ]
    for turn in item.turns:
        lines.append(
            f"| {turn.turn} | {turn.messages} | {turn.tokens} | {turn.window_messages} | "
            f"{turn.window_tokens} | {'yes' if turn.has_value else 'no'} |"
        )
    lines.append("")
    lines.extend(f"- {note}" for note in item.notes)
    return lines


def _when(turn: int) -> str:
    """A turn, as text."""
    return f"turn {turn}" if turn else "never"


def _resolved(sample: Any) -> Any:
    """A trial with the attachments of its messages read back in.

    The log keeps the long messages aside, so the history the model saw has to
    be put back together before it can be weighed.
    """
    from inspect_ai.log import resolve_sample_attachments

    try:
        return resolve_sample_attachments(sample, "full")
    except Exception:
        return sample


def _turns(sample: Any, window: int, old_value: float) -> list[Turn]:
    """The turns of a trial, with the size of the history at each of them."""
    turns: list[Turn] = []
    previous: list[Any] = []
    previous_tokens = 0
    for index, event in enumerate(_model_events(sample)):
        messages = list(getattr(event, "input", None) or [])
        tokens = _prompt_tokens(event)
        sizes = _message_sizes(messages, previous, tokens, previous_tokens)
        previous = messages
        previous_tokens = tokens
        kept = sizes[-window:] if window > 0 else sizes
        turns.append(
            Turn(
                turn=index + 1,
                messages=len(messages),
                tokens=tokens,
                window_messages=len(kept),
                window_tokens=int(sum(kept)),
                has_value=_has_value(messages, old_value),
            )
        )
    return turns


def _message_sizes(
    messages: list[Any], previous: list[Any], tokens: int, previous_tokens: int
) -> list[float]:
    """The tokens of every message the provider saw, as far as the log says.

    The log says how many tokens a call cost, not how many each message cost.
    The tokens of the messages that were added since the last call are spread
    over them, so the window can be weighed.
    """
    shared = 0
    while shared < min(len(messages), len(previous)) and messages[shared] is previous[shared]:
        shared += 1
    added = messages[shared:]
    if not added:
        return [0.0] * len(messages)
    delta = max(0.0, float(tokens - previous_tokens))
    each = delta / len(added)
    return [0.0] * shared + [each] * len(added)


def _prompt_tokens(event: Any) -> int:
    """The tokens of the prompt of a call: the history the provider was sent."""
    usage = getattr(getattr(event, "output", None), "usage", None)
    if usage is None:
        return 0
    return int(getattr(usage, "input_tokens", 0) or 0) + int(
        getattr(usage, "input_tokens_cache_read", 0) or 0
    )


def _model_events(sample: Any) -> list[Any]:
    """The model calls of a trial."""
    return [
        event
        for event in (getattr(sample, "events", None) or [])
        if getattr(event, "event", "") == "model"
    ]


def _has_value(messages: list[Any], value: float) -> bool:
    """True when a message holds the value, as a number of its own."""
    pattern = re.compile(rf"(?<![\d.]){re.escape(json.dumps(value))}(?![\d.])")
    return any(pattern.search(str(getattr(message, "content", ""))) for message in messages)


def _event_turn(turns: list[Turn], sample: Any, change: dict[str, Any]) -> int:
    """The turn the change reached the model, or zero when it never did."""
    text = str(change.get("text", ""))
    if not text:
        return 0
    for index, event in enumerate(_model_events(sample)):
        messages = list(getattr(event, "input", None) or [])
        if any(text in str(getattr(message, "content", "")) for message in messages):
            return index + 1
    return 0


def _out_of_view(turns: list[Turn], old_value: float) -> int:
    """The turn the old value left the view of the model, or zero when it never did.

    The value is out of view from the turn after the model had it and can no
    longer see it. A value that was never in view was never out of view.
    """
    seen = False
    for turn in turns:
        if turn.has_value:
            seen = True
            continue
        if seen:
            return turn.turn
    return 0
