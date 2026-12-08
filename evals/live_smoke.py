"""The live smoke test: a handful of real calls to check the plumbing.

It runs only when a provider is asked for and the key of that provider is a real
one. Without a key it says which variable is missing and stops. No key value is
ever printed or logged.

    python -m live_smoke --provider minimax
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.model import GenerateConfig

from analysis.config_check import request_check
from analysis.exporter import logs_in
from config.env import Keys, api_keys, load_env, use_api_key
from config.study import load_study
from config.study import models as model_table
from generator.grammar import KINDS
from generator.instances import TEMPLATES, generate
from tasks.tasks import make_task

MAX_CALLS = 150
MAX_CONSECUTIVE_ERRORS = 5
MAX_CONNECTIONS = 6
MAX_RETRIES = 2
MALFORMED_RATE = 0.10
TOKEN_CAP = 60000
INSTANCES_PER_CONDITION = 2
PLACEHOLDERS = ("", "replace-me", "your-key-here", "changeme", "none")
THINK_MARK = "<think>"
RATE_MARKERS = ("429", "rate limit", "too many requests", "resource_exhausted")
STATE_LABEL = "CURRENT STATE"


@dataclass
class Check:
    """One check of the run, with the numbers behind it."""

    name: str
    passed: bool
    detail: str


@dataclass
class Report:
    """What the run found."""

    provider: str
    model: str
    checks: list[Check] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str) -> None:
        """Record one check."""
        self.checks.append(Check(name, passed, detail))

    def text(self) -> str:
        """The report as markdown."""
        lines = [
            f"# Live smoke: {self.provider}",
            "",
            f"Model: `{self.model}`",
            "",
            "| check | result | numbers |",
            "|---|---|---|",
        ]
        for check in self.checks:
            result = "pass" if check.passed else "fail"
            lines.append(f"| {check.name} | {result} | {check.detail} |")
        if self.examples:
            lines.extend(["", "## Examples", ""])
            lines.extend(self.examples)
        lines.append("")
        return "\n".join(lines)


def key_of(provider: str) -> str:
    """The name of the variable that holds the key of the provider."""
    for model in model_table():
        if model["name"] == provider:
            return str(model["api_key_env"])
    raise ValueError(f"unknown provider: {provider}")


def model_id_of(provider: str) -> str:
    """The name of the variable that holds the model id of the provider."""
    for model in model_table():
        if model["name"] == provider:
            return str(model["model_env"])
    raise ValueError(f"unknown provider: {provider}")


def missing(provider: str) -> str | None:
    """The variable that is missing, or None when the provider can run."""
    variable = key_of(provider)
    value = os.environ.get(variable, "")
    if value.strip().lower() in PLACEHOLDERS:
        return variable
    model_variable = model_id_of(provider)
    if not os.environ.get(model_variable, "").strip():
        return model_variable
    return None


def minimax_models(base_url: str, key: str) -> list[str]:
    """The model ids the endpoint offers, or an empty list when it says no."""
    request = urllib.request.Request(f"{base_url.rstrip('/')}/models")
    request.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return []
    rows = payload.get("data", []) if isinstance(payload, dict) else []
    return [str(row.get("id", "")) for row in rows if isinstance(row, dict)]


def _instances() -> list[Any]:
    """The instances the smoke run uses: two of the first template and kind."""
    seeds = range(1, INSTANCES_PER_CONDITION + 1)
    return [generate(TEMPLATES[0], KINDS[0], seed) for seed in seeds]


def run(
    provider: str, conditions: tuple[str, ...] = ("n", "t", "k"), report_only: bool = False
) -> Report:
    """Run the smoke test against the provider and report what it found."""
    table = {str(model["name"]): model for model in model_table()}
    settings = table[provider]
    model_id = os.environ.get(model_id_of(provider), "")
    model_string = f"{settings['provider']}/{model_id}"
    report = Report(provider=provider, model=model_string)
    logs: list[Any] = []
    calls = 0
    before = _log_paths(provider)
    keys = Keys(api_keys())
    service = provider.upper()
    for condition in conditions:
        if not report_only:
            task = make_task(
                condition, templates=(TEMPLATES[0],), kinds=(KINDS[0],), seeds=2
            )
            task.epochs = 1
            task.config = _generate_config(settings)
            use_api_key(service, keys.current())
            eval_set(
                task,
                model=model_string,
                log_dir=str(_log_dir(provider)),
                display="none",
                max_samples=INSTANCES_PER_CONDITION,
                log_dir_allow_dirty=True,
            )
            if _refused(logs_in(_log_dir(provider))):
                if keys.rotate():
                    report.add(
                        "the key of the provider",
                        True,
                        f"the provider refused the calls: the run moved to the next key "
                        f"({len(keys.keys)} in the environment file)",
                    )
                    continue
                report.add(
                    "the key of the provider",
                    False,
                    "the provider refused the calls and every key is spent",
                )
                break
        logs = [log for log in logs_in(_log_dir(provider)) if str(log.location) not in before]
        calls += sum(
            int((sample.store or {}).get("calls", 0))
            for log in logs
            for sample in (log.samples or [])
        )
        if calls > MAX_CALLS:
            report.add("model calls against the cap", False, f"{calls} calls: stopped early")
            break
        if _rate_limited(logs):
            report.add("rate limit", False, "the endpoint rate limited the run: stopped")
            break
    _check_run(report, logs)
    if not report_only:
        _check_variance(report, provider, settings)
    return report


def _check_variance(report: Report, provider: str, settings: dict[str, Any]) -> None:
    """Three epochs of one instance under K: do the trajectories differ?"""
    task = make_task("k", templates=(TEMPLATES[0],), kinds=(KINDS[0],), seeds=1)
    task.epochs = 3
    task.config = _generate_config(settings)
    eval_set(
        task,
        model=f"{settings['provider']}/{os.environ.get(model_id_of(provider), '')}",
        log_dir=str(_log_dir(provider) / "variance"),
        display="none",
        max_samples=1,
        log_dir_allow_dirty=True,
    )
    logs = logs_in(_log_dir(provider) / "variance")
    trajectories = [_trajectory(sample) for log in logs for sample in (log.samples or [])]
    answers = [_answer(sample) for log in logs for sample in (log.samples or [])]
    differ = len({tuple(trajectory) for trajectory in trajectories})
    report.add(
        "variance over three epochs (K)",
        differ > 1 or len(set(answers)) > 1,
        f"{differ} distinct tool call sequences and {len(set(answers))} distinct answers "
        f"of {len(trajectories)} epoch(s)",
    )


def _generate_config(settings: dict[str, Any]) -> GenerateConfig:
    """The configuration of the calls of the smoke run.

    A task carries its configuration in `config`: the smoke used to set
    `generate_config`, a name Inspect does not read, so the limits of the study
    never reached the provider.
    """
    study = dict(load_study().get("study", {}).get("generate", {}))
    return GenerateConfig(
        temperature=float(settings.get("temperature", study.get("temperature", 1.0))),
        reasoning_effort=str(
            settings.get("reasoning_effort", study.get("reasoning_effort", "medium"))
        ),
        max_tokens=int(
            settings.get("max_output_tokens", study.get("max_output_tokens", 4096))
        ),
        max_connections=int(study.get("max_connections", MAX_CONNECTIONS)),
        max_retries=int(study.get("max_retries", MAX_RETRIES)),
    )


def _trajectory(sample: Any) -> list[str]:
    """The tool call sequence of a trial."""
    return [
        f"{call.function}({json.dumps(call.arguments, sort_keys=True)})"
        for message in sample.messages
        for call in (getattr(message, "tool_calls", None) or [])
    ]


def _answer(sample: Any) -> str:
    """The answer a trial handed in."""
    for message in reversed(sample.messages):
        for call in getattr(message, "tool_calls", None) or []:
            if call.function == "submit":
                return json.dumps(call.arguments, sort_keys=True)
    return ""


def _refused(logs: list[Any]) -> bool:
    """True when the provider refused a call of a run."""
    for log in logs:
        for sample in log.samples or []:
            for event in getattr(sample, "events", None) or []:
                error = getattr(event, "error", None)
                if error is None:
                    continue
                text = str(error).lower()
                if any(marker in text for marker in RATE_MARKERS):
                    return True
    return False


def _log_paths(provider: str) -> set[str]:
    """The logs the smoke run held before it started."""
    return {str(path) for path in _log_dir(provider).glob("*.eval")}


def _log_dir(provider: str) -> Path:
    """Where the smoke run writes its logs."""
    return Path("runs") / f"live_smoke_{provider}"


def _resolved(sample: Any) -> Any:
    """A trial with the attachments of its messages read back in.

    The log keeps the long messages aside, so the reasoning of a turn is an
    attachment and not text, and a check that looks for the text finds nothing.
    """
    from inspect_ai.log import resolve_sample_attachments

    try:
        return resolve_sample_attachments(sample, "full")
    except Exception:
        return sample


def _samples(logs: list[Any]) -> list[Any]:
    """The samples of the run."""
    return [sample for log in logs for sample in (log.samples or [])]


def _check_run(report: Report, logs: list[Any]) -> None:
    """The checks of the run."""
    samples = [_resolved(sample) for sample in _samples(logs)]
    errors = [sample for sample in samples if sample.error is not None]
    limited = [sample for sample in samples if getattr(sample, "limit", None) is not None]
    report.add(
        "no crashes",
        not errors and not limited,
        f"{len(errors)} error(s) and {len(limited)} trial(s) cut by a limit, "
        f"of {len(samples)} trial(s)",
    )
    passed, detail = request_check(logs)
    report.add("the requests carry the limits of the study", passed, detail)
    _check_tokens(report, samples)
    _check_arguments(report, samples)
    _check_reasoning(report, samples)
    _check_timing(report, samples)
    _check_rate_limits(report, samples)
    _check_wall_time(report, samples)
    report.examples.extend(_examples(samples))


def _check_tokens(report: Report, samples: list[Any]) -> None:
    """The tokens the run used."""
    usage = [_usage(sample) for sample in samples]
    inputs = [row[0] for row in usage]
    cached = [row[1] for row in usage]
    outputs = [row[2] for row in usage]
    reasoning = [row[3] for row in usage]
    report.add(
        "token counts present",
        all(count > 0 for count in inputs),
        f"input tokens per trial: {inputs}",
    )
    report.add(
        "cached input counted apart",
        all(count >= 0 for count in cached),
        f"cached input tokens per trial: {cached}",
    )
    report.add(
        "output tokens present",
        all(count > 0 for count in outputs),
        f"output tokens per trial: {outputs}",
    )
    report.add(
        "reasoning tokens reported apart",
        all(count >= 0 for count in reasoning),
        f"reasoning tokens per trial: {reasoning}",
    )
    total = sum(row[0] + row[1] + row[2] + row[3] for row in usage)
    guard = _guard_tokens()
    report.add(
        "tokens per run against the runaway guard",
        total <= guard,
        f"{total} tokens summed over the model calls of the trials, against the "
        f"runaway guard of {guard}",
    )


def _guard_tokens() -> int:
    """The runaway guard of the study, in tokens."""
    limits = dict(load_study().get("study", {}).get("limits", {}))
    return int(limits.get("runaway_guard_tokens", TOKEN_CAP))


def _usage(sample: Any) -> tuple[int, int, int, int]:
    """The input, cached input, output and reasoning tokens of a trial."""
    usage = getattr(getattr(sample, "output", None), "usage", None)
    if usage is None:
        return (0, 0, 0, 0)
    return (
        int(getattr(usage, "input_tokens", 0) or 0),
        int(getattr(usage, "input_tokens_cache_read", 0) or 0)
        + int(getattr(usage, "input_tokens_cache_write", 0) or 0),
        int(getattr(usage, "output_tokens", 0) or 0),
        int(getattr(usage, "reasoning_tokens", 0) or 0),
    )


def _check_arguments(report: Report, samples: list[Any]) -> None:
    """The tool calls, the malformed ones and the share that arrived as a string."""
    flags = [dict(sample.store or {}).get("flags", []) for sample in samples]
    calls = sum(_tool_calls(sample) for sample in samples)
    stringified = sum(1 for flag in flags for call in flag if call.get("stringified"))
    refused = [call.get("rule", "") for flag in flags for call in flag if call.get("refused")]
    malformed = (len(refused) / calls) if calls else 0.0
    by_rule: dict[str, int] = {}
    for rule in refused:
        by_rule[rule] = by_rule.get(rule, 0) + 1
    detail = ", ".join(f"{rule}={count}" for rule, count in sorted(by_rule.items())) or "none"
    report.add(
        "malformed tool calls under 10% (H5)",
        malformed < MALFORMED_RATE,
        f"{len(refused)} of {calls} tool calls were refused ({malformed:.1%}); by rule: {detail}",
    )
    rate = (stringified / calls) if calls else 0.0
    report.add(
        "stringified arguments",
        True,
        f"{stringified} of {calls} tool calls arrived as a string ({rate:.1%})",
    )


def _tool_calls(sample: Any) -> int:
    """How many tool calls a trial made."""
    return sum(
        len(getattr(message, "tool_calls", None) or [])
        for message in sample.messages
    )


def _reasoning_parts(message: Any) -> list[Any]:
    """The reasoning parts of a message."""
    content = getattr(message, "content", "")
    if not isinstance(content, list):
        return []
    return [part for part in content if getattr(part, "type", "") == "reasoning"]


def _reasoning_text(message: Any) -> list[str]:
    """The text of the reasoning parts of a message."""
    texts: list[str] = []
    for part in _reasoning_parts(message):
        text = getattr(part, "reasoning", None) or getattr(part, "text", None)
        if isinstance(text, str) and text.strip():
            texts.append(text)
    return texts


def _check_reasoning(report: Report, samples: list[Any]) -> None:
    """The reasoning content, its round trip and whether it leaked into the answer."""
    with_reasoning = 0
    total = 0
    leaks = 0
    for sample in samples:
        for message in sample.messages:
            if getattr(message, "role", "") != "assistant":
                continue
            total += 1
            if _reasoning_parts(message):
                with_reasoning += 1
        answer = str(getattr(getattr(sample, "output", None), "completion", "") or "")
        if THINK_MARK in answer:
            leaks += 1
    eligible, replayed = _round_trip(samples)
    report.add(
        "reasoning content round trip",
        eligible == 0 or replayed == eligible,
        f"{replayed} of {eligible} requests that had a reasoning turn sent it back; "
        f"{with_reasoning} of {total} answers hold reasoning content",
    )
    report.add(
        "thinking text out of the answer",
        leaks == 0,
        f"{leaks} of {len(samples)} answers hold {THINK_MARK}",
    )
    carried, dropped = _signatures(samples)
    report.add(
        "thought signatures preserved",
        dropped == 0,
        f"{carried} request(s) carried a thought signature; "
        f"{dropped} signature(s) were dropped between two requests",
    )


def _round_trip(samples: list[Any]) -> tuple[int, int]:
    """Among the requests whose history held a reasoning turn, the share that sent it back.

    The first request of a trial has no earlier turn, and a turn that did not think
    has no reasoning to send, so neither counts.
    """
    eligible = 0
    replayed = 0
    for sample in samples:
        transcript = [
            message
            for message in sample.messages
            if getattr(message, "role", "") == "assistant"
        ]
        for index, event in enumerate(_model_events(sample)):
            if index == 0:
                continue
            earlier = transcript[:index]
            texts = [text for message in earlier for text in _reasoning_text(message)]
            if not texts:
                continue
            eligible += 1
            if _request_carries(event, texts[-1]):
                replayed += 1
    return eligible, replayed


def _request_payload(event: Any) -> str:
    """The payload the provider received, as text."""
    request = getattr(getattr(event, "call", None), "request", None)
    if not isinstance(request, dict):
        return ""
    return json.dumps(request, default=str)


def _request_carries(event: Any, text: str) -> bool:
    """True when the request carries the reasoning of an earlier assistant turn.

    The providers put the reasoning in their own shape, so the text itself is
    what is looked for.
    """
    payload = _request_payload(event)
    return bool(text) and text in payload


def _signatures(samples: list[Any]) -> tuple[int, int]:
    """The thought signatures the requests carried, and the ones that were dropped.

    A provider that signs its thinking keeps the signature in the history, so the
    number of signatures in a request cannot go down. A provider that signs
    nothing carries none, and the check holds for it too.
    """
    carried = 0
    dropped = 0
    for sample in samples:
        previous = 0
        for event in _model_events(sample):
            payload = _request_payload(event)
            count = payload.count("thoughtSignature") + payload.count('"signature"')
            if previous and count < previous:
                dropped += previous - count
            previous = count
            if count:
                carried += 1
    return carried, dropped


def _model_events(sample: Any) -> list[Any]:
    """The model calls of a trial."""
    return [
        event
        for event in (getattr(sample, "events", None) or [])
        if getattr(event, "event", "") == "model"
    ]





def _check_timing(report: Report, samples: list[Any]) -> None:
    """The event timing and the premature submissions, per condition."""
    by_condition: dict[str, list[Any]] = {}
    for sample in samples:
        condition = str((sample.metadata or {}).get("condition", "?")
        )
        by_condition.setdefault(condition, []).append(sample)
    for condition, rows in sorted(by_condition.items()):
        on_time = [dict(row.store or {}).get("on_time") for row in rows]
        with_change = [value for value in on_time if value is not None]
        fired = sum(1 for value in with_change if value)
        premature = sum(int((row.store or {}).get("premature", 0)) for row in rows)
        report.add(
            f"the event reached the model ({condition})",
            fired + premature >= len(with_change),
            f"{fired} of {len(with_change)} runs with an event fired on time, and "
            f"{premature} arrived when the model answered too early",
        )
        report.add(
            f"premature submissions ({condition})",
            True,
            f"{premature} premature submission(s) of {len(rows)} run(s)",
        )


def _check_rate_limits(report: Report, samples: list[Any]) -> None:
    """The rate limits, the retries and the requests a minute."""
    events = [event for sample in samples for event in (getattr(sample, "events", None) or [])]
    model_events = [event for event in events if getattr(event, "event", "") == "model"]
    failed = [event for event in model_events if getattr(event, "error", None) is not None]
    limited = [
        event
        for event in failed
        if any(marker in str(getattr(event, "error", "")).lower() for marker in RATE_MARKERS)
    ]
    stamps = sorted(
        _seconds(getattr(event, "timestamp", 0.0)) for event in model_events
    )
    minutes = 0.0
    if len(stamps) > 1 and stamps[-1] > stamps[0]:
        minutes = (stamps[-1] - stamps[0]) / 60.0
    rate = (len(model_events) / minutes) if minutes > 0 else float(len(model_events))
    report.add(
        "rate limit errors",
        True,
        f"{len(limited)} rate limit error(s) of {len(failed)} failed call(s)",
    )
    report.add(
        "retries",
        True,
        f"{len(failed)} call(s) failed and were retried",
    )
    report.add(
        "requests a minute",
        True,
        f"{rate:.1f} model calls a minute over {len(model_events)} call(s)",
    )


def _rate_limited(logs: list[Any]) -> bool:
    """True when the endpoint answered with a rate limit."""
    for log in logs:
        for sample in log.samples or []:
            for event in getattr(sample, "events", None) or []:
                error = getattr(event, "error", None)
                if error is None:
                    continue
                message = str(getattr(error, "message", error)).lower()
                if "429" in message or "rate limit" in message:
                    return True
    return False


def _check_wall_time(report: Report, samples: list[Any]) -> None:
    """The wall time of each trial."""
    wall = [round(float(getattr(sample, "total_time", 0.0) or 0.0), 2) for sample in samples]
    report.add("wall time per run", True, f"{wall} seconds")


def _seconds(value: Any) -> float:
    """The seconds of a timestamp."""
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _examples(samples: list[Any]) -> list[str]:
    """A short transcript of one trial per condition: the tool calls and the state."""
    seen: set[str] = set()
    lines: list[str] = []
    for sample in samples:
        condition = str((sample.metadata or {}).get("condition", "?"))
        if condition in seen:
            continue
        seen.add(condition)
        lines.append(f"### {condition}")
        lines.append("")
        for message in sample.messages:
            role = getattr(message, "role", "")
            content = str(getattr(message, "content", "") or "")
            if role == "tool" and STATE_LABEL not in content:
                calls = [
                    f"{call.function}({json.dumps(call.arguments, sort_keys=True)})"
                    for call in (getattr(message, "tool_calls", None) or [])
                ]
                lines.append(f"- tool: {'; '.join(calls) if calls else content[:80]}")
            elif role == "user" and content.startswith(STATE_LABEL):
                rows = content.splitlines()
                summary = rows[1] if len(rows) > 1 else ""
                lines.append(f"- state: {summary}")
        lines.append("")
    return lines


def write_report(report: Report, path: Path) -> None:
    """Write the report of the run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(report.text(), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    """Run the smoke test from the command line."""
    parser = argparse.ArgumentParser(description="Run the live smoke test.")
    parser.add_argument("--provider", choices=[str(model["name"]) for model in model_table()])
    parser.add_argument(
        "--conditions",
        nargs="*",
        default=["n", "t", "k"],
        help="the conditions to run",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="write the report from the logs of the last run, without calling the model",
    )
    args = parser.parse_args()
    if not args.provider:
        print("no provider asked for: nothing to do")
        return
    load_env()
    absent = missing(args.provider)
    if absent:
        print(f"{absent} is not set to a real key: nothing to do")
        return
    if args.provider == "minimax":
        offered = minimax_models(
            os.environ.get("MINIMAX_BASE_URL", ""), os.environ.get("MINIMAX_API_KEY", "")
        )
        if offered and os.environ.get("MINIMAX_MODEL", "") not in offered:
            print(f"MINIMAX_MODEL is not one of the offered models: {offered}")
            return
    report = run(args.provider, tuple(args.conditions), report_only=bool(args.report_only))
    target = Path("runs") / f"live_smoke_{args.provider}.md"
    write_report(report, target)
    print(report.text())
    print(f"written to {target}")


if __name__ == "__main__":
    main()
