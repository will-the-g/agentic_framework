"""The graceful stop of a run.

A SIGINT asks the run to stop: no new sample starts, the samples that are in
flight finish within a grace period, and the run writes a manifest of the trials
that are done and the ones that are not. The manifest is for humans and for
checking; the resume itself works from the logs alone.
"""

from __future__ import annotations

import json
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class GracefulStop(Exception):
    """Raised when a sample starts after the run was asked to stop."""


@dataclass
class Stopper:
    """The process-wide stop flag and the grace period that follows it."""

    grace_seconds: float = 60.0
    requested_at: float | None = None

    def install(self) -> None:
        """Ask for an interrupt to stop the run instead of killing it."""
        try:
            signal.signal(signal.SIGINT, self._handle)
        except ValueError:
            pass
        if hasattr(signal, "SIGBREAK"):
            try:
                signal.signal(signal.SIGBREAK, self._handle)
            except ValueError:
                pass

    def _handle(self, signum: int, frame: Any) -> None:
        """The signal handler: remember the moment, keep running."""
        if self.requested_at is None:
            self.requested_at = time.time()

    @property
    def requested(self) -> bool:
        """True when the run was asked to stop."""
        return self.requested_at is not None

    @property
    def deadline(self) -> float:
        """When the grace period ends."""
        return (self.requested_at or time.time()) + self.grace_seconds

    def remaining(self) -> float:
        """How long the grace period still has."""
        return max(0.0, self.deadline - time.time())

    def wait(self) -> None:
        """Wait out the grace period."""
        while self.remaining() > 0:
            time.sleep(min(0.2, self.remaining()))


STOPPER = Stopper()


def write_manifest(
    path: Path,
    done: list[str],
    not_done: list[str],
    config_hash: str,
) -> dict[str, Any]:
    """Write the manifest of a stopped run and return it."""
    manifest = {
        "done": sorted(done),
        "not_done": sorted(not_done),
        "config_hash": config_hash,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
    return manifest
