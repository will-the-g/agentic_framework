"""The long check: does the long track measure anything at all?

The long track of round 0 measured nothing: the window of the harness never
overflowed, the summariser was never called, and the change never arrived after
the old value had left the view. This module runs a small long track against a
real model and says whether the three things the track needs happened:

- the old value was out of the view of the model when the change arrived;
- the summary of the condition C was called at least once;
- the change arrived at least a window and a half of history after the model
  first used the value.

The check fails loudly when any of them did not happen: a long track that
measured nothing is not a result, it is a broken run.
"""

from __future__ import annotations

from typing import Any

EVENT_WINDOWS = 1.5


def checks(rows: list[dict[str, Any]]) -> list[tuple[str, bool, str]]:
    """The checks of a long track run, and what each of them found."""
    trials = [row for row in rows if int(row.get("long_track", 0) or 0) > 0]
    if not trials:
        cut = [
            row
            for row in rows
            if row.get("hit_guard") or str(row.get("outcome", "")) == "infrastructure_error"
        ]
        detail = (
            f"{len(rows)} trial(s) ran and {len(cut)} of them were cut by the provider"
            if cut
            else "no trial of the run was a long track trial"
        )
        return [("the long track ran", False, detail)]

    events = [row for row in trials if int(row.get("long_event_turn", 0) or 0) > 0]
    out_of_view = [
        row
        for row in trials
        if 0 < int(row.get("long_out_of_view", 0) or 0)
        and int(row.get("long_out_of_view", 0) or 0)
        <= int(row.get("long_event_turn", 0) or 0)
    ]
    timing = [
        row
        for row in trials
        if int(row.get("long_event_turn", 0) or 0) > 0
        and int(row.get("long_event_growth", 0) or 0)
        >= EVENT_WINDOWS * int(row.get("long_window_tokens", 0) or 0)
    ]
    summaries = [
        row
        for row in trials
        if str(row.get("condition", "")) == "c" and int(row.get("summary_calls", 0) or 0) > 0
    ]
    failures = [
        row for row in trials if str(row.get("outcome", "")) == "long_track_protocol_failure"
    ]
    return [
        (
            "the change arrived in every trial",
            len(events) == len(trials),
            f"{len(events)} of {len(trials)} trial(s) saw the change",
        ),
        (
            "the old value was out of view when the change arrived",
            len(out_of_view) == len(trials),
            f"{len(out_of_view)} of {len(trials)} trial(s) had it out of view",
        ),
        (
            "the change arrived a window and a half after the first use",
            len(timing) == len(trials),
            f"{len(timing)} of {len(trials)} trial(s) were late enough",
        ),
        (
            "the summary of the condition C was called",
            bool(summaries),
            f"{len(summaries)} trial(s) of the condition C called the summariser",
        ),
        (
            "no trial broke the protocol of the track",
            not failures,
            f"{len(failures)} trial(s) broke the protocol",
        ),
    ]


def report(rows: list[dict[str, Any]]) -> str:
    """The report of a long track run: the trials and the checks."""
    lines = [
        "| condition | trial | turns | first use | event | out of view | growth | "
        "window | summaries | outcome |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if int(row.get("long_track", 0) or 0) <= 0:
            continue
        lines.append(
            f"| {row.get('condition', '')} | {row.get('trial_id', '')} | "
            f"{row.get('turns', 0)} | {row.get('long_first_use', 0)} | "
            f"{row.get('long_event_turn', 0)} | {row.get('long_out_of_view', 0)} | "
            f"{row.get('long_event_growth', 0)} | {row.get('long_window_tokens', 0)} | "
            f"{row.get('summary_calls', 0)} | {row.get('outcome', '')} |"
        )
    lines.append("")
    lines.append("| check | result | numbers |")
    lines.append("|---|---|---|")
    for name, passed, detail in checks(rows):
        lines.append(f"| {name} | {'pass' if passed else 'FAIL'} | {detail} |")
    lines.append("")
    return "\n".join(lines)


def passed(rows: list[dict[str, Any]]) -> bool:
    """True when every check of the long track holds."""
    return all(passed for _, passed, _ in checks(rows))
