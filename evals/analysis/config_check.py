"""The check that the configuration of the study reached the provider.

A task carries its configuration in `config`; `generate_config` is a name
Inspect does not read. The limits of the study are therefore only real when the
request the provider received carries them, and this is the check that says so:
it reads the logs of a run and looks at the requests that were sent.

The limit of the output travels in the request under a name that depends on the
provider (`max_tokens` for the OpenAI-compatible ones, `maxOutputTokens` for
Google), and the limit of the concurrency is a setting of the client, which the
log keeps in the configuration of the plan.
"""

from __future__ import annotations

from typing import Any

MAX_TOKEN_KEYS = ("max_tokens", "maxOutputTokens", "max_output_tokens")


def request_check(logs: list[Any]) -> tuple[bool, str]:
    """True when the requests of a run carry the limits of the study.

    The detail says how many requests were looked at and what was missing, so a
    failure names the request that did not carry the limit.
    """
    requests = 0
    without_tokens = 0
    connections: set[int | None] = set()
    for log in logs:
        plan = getattr(log, "plan", None)
        config = getattr(plan, "config", None)
        connections.add(getattr(config, "max_connections", None))
        for sample in log.samples or []:
            for event in getattr(sample, "events", None) or []:
                if getattr(event, "event", "") != "model":
                    continue
                request = getattr(getattr(event, "call", None), "request", None)
                if not isinstance(request, dict):
                    continue
                requests += 1
                if not any(key in request for key in MAX_TOKEN_KEYS):
                    without_tokens += 1
    if not requests:
        return False, "no request of the run was in the log"
    if without_tokens:
        return (
            False,
            f"{without_tokens} of {requests} request(s) carried no limit of the output",
        )
    if connections and None in connections:
        return False, "the configuration of the run carried no limit of the concurrency"
    return (
        True,
        f"{requests} request(s) carried the limit of the output, and the configuration "
        f"of the plan carried the limit of the concurrency {sorted(str(c) for c in connections)}",
    )
