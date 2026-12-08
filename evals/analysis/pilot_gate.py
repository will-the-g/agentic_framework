"""The gate of the pilot: is the stale use of the study real, and where is it?

The pilot asks one question before the study spends its rounds: does the
baseline (the condition N, which holds no state) ever answer with a value the
change made wrong? Round 0 says it never does, on every kind and every
condition, and the reason is that the tasks do not put any pressure on the
state. This module holds the rule that decides what to do with that answer.

The rule is pre-registered: it is written, tested and committed with its hash
before the pilot runs, so the rule cannot be fitted to the numbers it judges.

    SU_N(track) = the trials of the condition N on the track whose answer holds
                  a value the change made wrong, over the trials of the
                  condition N on the track that the provider answered.

The decision, in full:

- the gate is applied only when the tasks are neither broken nor saturated
  (the success of N on the short track is strictly between 0 and 1) and every
  track has at least eight answered trials of N;
- SU_N(long) >= 15%: the long track is the primary track and the rounds run;
- SU_N(long) < 15% and SU_N(short) < 15%: the study stops, and the gate report
  holds three concrete redesigns and an offline test of the cheapest;
- SU_N(long) < 15% and SU_N(short) >= 15%: the short track is primary, the
  rounds run on it, and the long track is demoted to a secondary measurement;
- a track with fewer than eight answered trials of N is not measured: the gate
  falls back to the track that is, and says so.

The threshold is applied to the point estimate and not to the interval: the
gate asks whether the phenomenon is there at all, and the intervals of a pilot
of this size are too wide to answer that.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

THRESHOLD = 0.15
MIN_TRIALS = 8

BASELINE = "n"
INFRASTRUCTURE = "infrastructure_error"

GO_LONG = "go-long"
GO_SHORT = "go-short"
STOP = "stop"
INCONCLUSIVE = "inconclusive"

# The files that hold the rule: the document that writes it down and the code
# that applies it. Their digests are recorded before the pilot runs.
HASHED = ("config/pilot_gate.md", "analysis/pilot_gate.py")
HASH_FILE = Path("config/pilot_gate.sha256")


@dataclass(frozen=True)
class Track:
    """What one track of the pilot measured for the baseline."""

    name: str
    stale: int
    trials: int
    success: int

    @property
    def rate(self) -> float:
        """The share of the answered trials of N that used a stale value."""
        return self.stale / self.trials if self.trials else 0.0

    @property
    def measured(self) -> bool:
        """True when the track holds enough answered trials of N to be read."""
        return self.trials >= MIN_TRIALS

    def as_dict(self) -> dict[str, Any]:
        """The track as plain data."""
        return {
            "name": self.name,
            "stale": self.stale,
            "trials": self.trials,
            "success": self.success,
            "rate": self.rate,
            "measured": self.measured,
        }


@dataclass(frozen=True)
class Decision:
    """What the gate says, and the numbers it read."""

    outcome: str
    reason: str
    long: Track
    short: Track

    @property
    def goes(self) -> bool:
        """True when the rounds of the study may run."""
        return self.outcome in (GO_LONG, GO_SHORT)

    def as_dict(self) -> dict[str, Any]:
        """The decision as plain data."""
        return {
            "outcome": self.outcome,
            "reason": self.reason,
            "goes": self.goes,
            "long": self.long.as_dict(),
            "short": self.short.as_dict(),
        }


def track_of(name: str, rows: list[dict[str, Any]]) -> Track:
    """What a track of the pilot measured for the baseline."""
    own = [
        row
        for row in rows
        if str(row.get("condition", "")) == BASELINE
        and str(row.get("outcome", "")) != INFRASTRUCTURE
    ]
    return Track(
        name=name,
        stale=sum(int(row.get("stale_use", 0)) for row in own),
        trials=len(own),
        success=sum(int(row.get("success", 0)) for row in own),
    )


def decide(long_rows: list[dict[str, Any]], short_rows: list[dict[str, Any]]) -> Decision:
    """The decision of the gate, read on the rows of the pilot."""
    long = track_of("long", long_rows)
    short = track_of("short", short_rows)
    if not short.measured:
        return Decision(
            INCONCLUSIVE,
            f"the short track holds {short.trials} answered trial(s) of N, "
            f"and the gate needs {MIN_TRIALS}",
            long,
            short,
        )
    if short.trials and not 0 < short.success < short.trials:
        return Decision(
            INCONCLUSIVE,
            f"N solved {short.success} of {short.trials} trial(s) on the short track: "
            "the tasks are broken or saturated, and the gate does not read them",
            long,
            short,
        )
    if not long.measured:
        if short.rate >= THRESHOLD:
            return Decision(
                GO_SHORT,
                f"the long track holds {long.trials} answered trial(s) of N and cannot be "
                f"read, and SU_N(short) is {short.rate:.1%}",
                long,
                short,
            )
        return Decision(
            STOP,
            f"the long track holds {long.trials} answered trial(s) of N and cannot be read, "
            f"and SU_N(short) is {short.rate:.1%}",
            long,
            short,
        )
    if long.rate >= THRESHOLD:
        return Decision(
            GO_LONG,
            f"SU_N(long) is {long.rate:.1%} over {long.trials} answered trial(s)",
            long,
            short,
        )
    if short.rate >= THRESHOLD:
        return Decision(
            GO_SHORT,
            f"SU_N(long) is {long.rate:.1%} over {long.trials} answered trial(s), and "
            f"SU_N(short) is {short.rate:.1%}",
            long,
            short,
        )
    return Decision(
        STOP,
        f"SU_N(long) is {long.rate:.1%} over {long.trials} answered trial(s), and "
        f"SU_N(short) is {short.rate:.1%} over {short.trials} answered trial(s)",
        long,
        short,
    )


def report(decision: Decision) -> str:
    """The gate, as a markdown table."""
    lines = [
        "| track | answered trials of N | stale uses | SU_N | success of N | measured |",
        "|---|---|---|---|---|---|",
    ]
    for track in (decision.long, decision.short):
        lines.append(
            f"| {track.name} | {track.trials} | {track.stale} | {track.rate:.1%} | "
            f"{track.success} | {'yes' if track.measured else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"The gate says: **{decision.outcome}**. {decision.reason}.",
            "",
        ]
    )
    return "\n".join(lines)


def digests(paths: Sequence[str] = HASHED) -> dict[str, str]:
    """The digest of each of the files that hold the rule.

    The line endings are normalized first: the repository stores LF and checks
    out CRLF on Windows, and a digest of the bytes of the disk would not be the
    digest of the file that was registered.
    """
    return {
        name: hashlib.sha256(Path(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in paths
    }


def record(path: Path = HASH_FILE, paths: Sequence[str] = HASHED) -> Path:
    """Write the digests of the rule, so that a later change of it is visible."""
    text = "".join(f"{digest}  {name}\n" for name, digest in digests(paths).items())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def verified(path: Path = HASH_FILE, paths: Sequence[str] = HASHED) -> bool:
    """True when the rule on the disk is the rule that was registered."""
    if not path.exists():
        return False
    recorded: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        recorded[name.strip()] = digest.strip()
    return recorded == digests(paths)


def main() -> None:
    """Write the digests of the rule."""
    print(f"wrote {record()}")


if __name__ == "__main__":
    main()
