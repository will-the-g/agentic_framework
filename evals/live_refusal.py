"""Offline: what the provider says when it refuses a call.

The plan of the provider refuses calls for a while and lets them through again.
The body of the refusal and the headers it came with say which limit was hit and
how long the window is, so they are written down when a refusal happens.

The key of the provider is never written down: the headers are copied without the
ones that carry it.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TARGET = Path("runs/last_429.json")
SECRET_HEADERS = ("authorization", "x-api-key", "cookie", "api-key")


@dataclass(frozen=True)
class Refusal:
    """What the provider said when it refused."""

    status: int
    body: str
    headers: dict[str, str]

    def as_dict(self) -> dict[str, Any]:
        """The refusal as plain data."""
        return {"status": self.status, "body": self.body, "headers": self.headers}


def _safe_headers(headers: Any) -> dict[str, str]:
    """The headers of a response, without the ones that carry a key."""
    kept: dict[str, str] = {}
    for name, value in dict(headers).items():
        if str(name).lower() in SECRET_HEADERS:
            continue
        kept[str(name)] = str(value)
    return kept


def capture(base_url: str, key: str, model: str, timeout: float = 30.0) -> Refusal | None:
    """Make one call and record the refusal, when the provider refuses it.

    The call is the smallest one the endpoint takes: one message, no tools. When
    the provider lets it through, nothing is written down.
    """
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            }
        ).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        return Refusal(error.code, body, _safe_headers(error.headers))
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    return None


def write(refusal: Refusal, target: Path = TARGET) -> Path:
    """Write the refusal down and say where it went."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(refusal.as_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return target


def capture_and_write(
    base_url: str, key: str, model: str, target: Path = TARGET
) -> Path | None:
    """Capture a refusal and write it down, when the provider refuses."""
    refusal = capture(base_url, key, model)
    if refusal is None:
        return None
    return write(refusal, target)


def main() -> None:
    """Capture a refusal with the key of the environment."""
    import os

    from config.env import load_env

    load_env()
    base_url = os.environ.get("MINIMAX_BASE_URL", "")
    key = os.environ.get("MINIMAX_API_KEY", "")
    model = os.environ.get("MINIMAX_MODEL", "")
    if not base_url or not key or not model:
        print("the provider is not configured: nothing to capture")
        return
    written = capture_and_write(base_url, key, model)
    print(f"wrote {written}" if written else "the provider let the call through")


if __name__ == "__main__":
    main()
