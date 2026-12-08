"""The environment the eval runs read.

The keys live in the `.env` file at the root of the repository. This module
loads them and never prints or returns a key value.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"

VARIABLES = (
    "MINIMAX_API_KEY",
    "MINIMAX_BASE_URL",
    "MINIMAX_MODEL",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "INSPECT_LOG_DIR",
)


def load_env(path: Path | None = None) -> tuple[str, ...]:
    """Load the environment file and return the names of the variables that are set.

    The values go into the environment; they are never returned or printed.
    """
    target = path if path is not None else ENV_PATH
    if target.exists():
        load_dotenv(target, override=False)
    return tuple(name for name in VARIABLES if os.environ.get(name))


def api_keys(service: str = "MINIMAX") -> tuple[str, ...]:
    """The keys of a service, in the order they are used.

    The environment file may hold any number of them: `MINIMAX_API_KEY` is the
    first, and `MINIMAX_API_KEY_1`, `MINIMAX_API_KEY_2` and so on follow it. The
    values are never printed and never returned one by one to the caller.
    """
    keys: list[str] = []
    plain = os.environ.get(f"{service}_API_KEY", "").strip()
    if plain:
        keys.append(plain)
    index = 1
    while True:
        value = os.environ.get(f"{service}_API_KEY_{index}", "").strip()
        if not value:
            break
        keys.append(value)
        index += 1
    return tuple(keys)


def use_api_key(service: str, key: str) -> None:
    """Put a key of a service in the environment, where the provider reads it.

    The provider of an OpenAI-compatible endpoint reads the key of its service
    when it is built, so the key of a run is the one that is in the environment
    when the run builds its model.
    """
    os.environ[f"{service}_API_KEY"] = key


class Keys:
    """The keys of a provider, and the one that is in use.

    A key that the provider refuses is spent: the run moves to the next one and
    the trials the refusal cut are run again under it. When every key is spent the
    run stops, and the loop that runs it waits for the plan to fill again.
    """

    def __init__(self, keys: tuple[str, ...]) -> None:
        self.keys = keys
        self.index = 0
        self.spent: list[int] = []

    def current(self) -> str:
        """The key that is in use."""
        if not self.keys:
            return ""
        return self.keys[self.index % len(self.keys)]

    def rotate(self) -> bool:
        """Move to the next key, and say whether an unused one is left."""
        if not self.keys:
            return False
        self.spent.append(self.index)
        self.index = (self.index + 1) % len(self.keys)
        return len(self.spent) < len(self.keys)

    def exhausted(self) -> bool:
        """True when every key has been spent."""
        return bool(self.keys) and len(self.spent) >= len(self.keys)


def log_dir() -> Path:
    """Where the run logs go, resolved against the root of the repository."""
    raw = os.environ.get("INSPECT_LOG_DIR", "./evals/runs/logs")
    path = Path(raw)
    if path.is_absolute():
        return path
    return REPO_ROOT / path
