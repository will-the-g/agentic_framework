"""The long track: the change arrives when the history of the trial says it may.

The long track asks whether a model keeps using a value that has changed. The
change may only arrive after the old value has left the window of the harness,
and after the history has grown by more than a window length: the schedule
follows what the model does and not the number of turns.

A trial of the long track that hands in an answer before the change has arrived
is nudged once: the task is not final yet. A model that hands in a second answer
before the change has arrived broke the protocol of the track, and the trial is
recorded as a protocol failure and not as a success or as a stale use.

The kind of the long track is the only one this touches: the other kinds of the
study keep the change on the turn the instance names.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from config.study import long_track as long_track_knobs
from generator.grammar import KIND_LATE, Spec

NUDGE = (
    "The task is not final yet: the answer cannot be handed in yet. Keep working "
    "on it, and hand the answer in when the task is done."
)
PROTOCOL_FAILURE = (
    "The answer cannot be handed in yet: the task is not final. This trial ended "
    "before the change the long track waits for arrived."
)
PROTOCOL_OUTCOME = "long_track_protocol_failure"


@dataclass
class LongTrack:
    """The state of a trial of the long track."""

    fact: str
    old_value: float
    new_value: float
    window_tokens: int
    event_windows: float
    first_use_turn: int = 0
    first_use_tokens: int = 0
    history_tokens: int = 0
    event_turn: int = 0
    event_tokens: int = 0
    event_growth: int = 0
    out_of_view_turn: int = 0
    nudged: int = 0
    protocol_failure: bool = False
    holds: list[Any] = field(default_factory=list)
    seen: set[int] = field(default_factory=set)

    @property
    def growth(self) -> int:
        """The tokens the history grew since the first use of the changed value."""
        if not self.first_use_turn:
            return 0
        return max(0, self.history_tokens - self.first_use_tokens)

    @property
    def wanted(self) -> int:
        """The tokens the history has to grow before the change may arrive."""
        return int(self.event_windows * self.window_tokens)

    def watch(self, messages: list[Any]) -> None:
        """Hold the messages that carry the old value of the change.

        The harness keeps the messages of the window and drops the rest, so the
        old value leaves the view when the messages that carried it are dropped.
        """
        for message in messages:
            if id(message) in self.seen:
                continue
            if value_in_text(str(getattr(message, "content", "")), self.old_value):
                self.seen.add(id(message))
                self.holds.append(message)

    def in_view(self, messages: list[Any]) -> bool:
        """True when the old value is still in the messages the model sees."""
        return any(id(message) in self.seen for message in messages)

    def out_of_view(self, messages: list[Any]) -> bool:
        """True when the old value has left the messages the model sees."""
        return bool(self.seen) and not self.in_view(messages)

    def note_use(self, turn: int, tokens: int) -> None:
        """The first turn in which the model had the old value in view."""
        if self.first_use_turn:
            return
        self.first_use_turn = turn
        self.first_use_tokens = tokens

    def note_history(self, tokens: int) -> None:
        """The size of the history the provider was sent."""
        self.history_tokens = tokens

    def due(self, messages: list[Any]) -> bool:
        """True when the change may arrive now.

        The old value has to be out of the view of the model, and the history has
        to have grown by more than a window length since the model first used
        the value.
        """
        if self.event_turn or not self.first_use_turn:
            return False
        if not self.out_of_view(messages):
            return False
        return self.growth >= self.wanted


def for_spec(spec: Spec, window: int) -> LongTrack | None:
    """The long track of an instance, when the instance is one.

    A trial of the long track is a trial of the kind that changes late, with a
    window to overflow. Every other trial of the study keeps the schedule it
    had.
    """
    if spec.kind != KIND_LATE or window <= 0 or not spec.changes:
        return None
    change = spec.changes[0]
    old = next(
        (fact.value for fact in spec.facts if fact.name == change.fact),
        change.value,
    )
    knobs = long_track_knobs()
    return LongTrack(
        fact=change.fact,
        old_value=old,
        new_value=change.value,
        window_tokens=int(knobs.get("window_tokens", 7000)),
        event_windows=float(knobs.get("event_windows", 1.5)),
    )


def value_in_text(text: str, value: float) -> bool:
    """True when the text holds the value as a number of its own."""
    pattern = re.compile(rf"(?<![\d.]){re.escape(json.dumps(value))}(?![\d.])")
    return bool(pattern.search(text))


def prompt_tokens(output: Any) -> int:
    """The tokens of the prompt of a call: the history the provider was sent."""
    usage = getattr(output, "usage", None)
    if usage is None:
        return 0
    return int(getattr(usage, "input_tokens", 0) or 0) + int(
        getattr(usage, "input_tokens_cache_read", 0) or 0
    )
