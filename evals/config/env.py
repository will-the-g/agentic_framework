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


def log_dir() -> Path:
    """Where the run logs go, resolved against the root of the repository."""
    raw = os.environ.get("INSPECT_LOG_DIR", "./evals/runs/logs")
    path = Path(raw)
    if path.is_absolute():
        return path
    return REPO_ROOT / path
