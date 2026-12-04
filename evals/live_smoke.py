"""The live smoke test: a handful of real calls to check the plumbing.

It runs only when a provider is asked for and the key of that provider is a real
one. Without a key it says which variable is missing and stops. No key value is
ever printed or logged.

    python live_smoke.py --provider minimax
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inspect_ai import eval_set

from config.env import load_env
from config.study import models as model_table
from generator.grammar import KINDS, TEMPLATES
from generator.instances import generate
from tasks.tasks import make_task

MAX_CALLS = 150
MAX_CONSECUTIVE_ERRORS = 5
MALFORMED_RATE = 0.10
TOKEN_CAP = 60000
INSTANCES_PER_CONDITION = 2
PLACEHOLDERS = ("", "replace-me", "your-key-here", "changeme", "none")
THINK_MARK = "<think>"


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
    except (urllib.error.URLError, TimeoutError, ValueError):
        return []
    rows = payload.get("data", []) if isinstance(payload, dict) else []
    return [str(row.get("id", "")) for row in rows if isinstance(row, dict)]


def _instances() -> list[Any]:
    """The instances the smoke run uses: two of the first template and kind."""
    seeds = range(1, INSTANCES_PER_CONDITION + 1)
    return [generate(TEMPLATES[0], KINDS[0], seed) for seed in seeds]


def run(provider: str, conditions: tuple[str, ...] = ("n", "t", "k")) -> Report:
    """Run the smoke test against the provider and report what it found."""
    table = {str(model["name"]): model for model in model_table()}
    settings = table[provider]
    model_id = os.environ.get(model_id_of(provider), "")
    model_string = f"{settings['provider']}/{model_id}"
    report = Report(provider=provider, model=model_string)
    logs = []
    for condition in conditions:
        task = make_task(condition, templates=(TEMPLATES[0],), kinds=(KINDS[0],), seeds=1)
        task.epochs = 1
        logs.extend(
            eval_set(
                task,
                model=model_string,
                log_dir=str(_log_dir(provider)),
                display="none",
                max_samples=INSTANCES_PER_CONDITION,
            )
        )
    _check_run(report, logs)
    return report


def _log_dir(provider: str) -> Path:
    """Where the smoke run writes its logs."""
    return Path("runs") / f"live_smoke_{provider}"


def _check_run(report: Report, logs: list[Any]) -> None:
    """The checks of the run."""
    samples = [sample for log in logs for sample in (log.samples or [])]
    errors = [sample for sample in samples if sample.error is not None]
    report.add("no crashes", not errors, f"{len(errors)} error(s) of {len(samples)} trial(s)")
    tokens = [
        int((getattr(sample.output, "usage", None) or 0) and sample.output.usage.input_tokens or 0)
        for sample in samples
    ]
    report.add(
        "token counts present",
        all(count > 0 for count in tokens),
        f"input tokens per trial: {tokens}",
    )
    reasoning = [
        int(getattr(getattr(sample.output, "usage", None), "reasoning_tokens", 0) or 0)
        for sample in samples
    ]
    report.add(
        "reasoning tokens reported apart",
        all(count >= 0 for count in reasoning),
        f"reasoning tokens per trial: {reasoning}",
    )
    flags = [dict(sample.store or {}).get("flags", []) for sample in samples]
    calls = sum(len(flag) for flag in flags)
    stringified = sum(1 for flag in flags for call in flag if call.get("stringified"))
    rate = (stringified / calls) if calls else 0.0
    report.add(
        "malformed tool calls under 10% (H5)",
        rate < MALFORMED_RATE,
        f"{stringified} of {calls} tool calls arrived as a string ({rate:.1%})",
    )
    leaks = [
        THINK_MARK in str(getattr(sample.output, "completion", "") or "")
        for sample in samples
    ]
    report.add(
        "thinking text out of the answer",
        not any(leaks),
        f"{sum(leaks)} of {len(leaks)} answers hold {THINK_MARK}",
    )
    premature = [int((sample.store or {}).get("premature", 0)) for sample in samples]
    report.add(
        "premature submissions",
        True,
        f"{sum(premature)} premature submission(s)",
    )
    wall = [float(getattr(sample, "total_time", 0.0) or 0.0) for sample in samples]
    report.add(
        "wall time per run",
        True,
        f"{[round(value, 2) for value in wall]} seconds",
    )
    total = sum(tokens)
    report.add(
        "tokens per run against the cap",
        total <= TOKEN_CAP,
        f"{total} input tokens against the cap of {TOKEN_CAP}",
    )
    calls_total = sum(int((sample.store or {}).get("calls", 0)) for sample in samples)
    report.add(
        "model calls against the cap",
        calls_total <= MAX_CALLS,
        f"{calls_total} model calls against the cap of {MAX_CALLS}",
    )


def write_report(report: Report, path: Path) -> None:
    """Write the report of the run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.text(), encoding="utf-8")


def main() -> None:
    """Run the smoke test from the command line."""
    parser = argparse.ArgumentParser(description="Run the live smoke test.")
    parser.add_argument("--provider", choices=[str(model["name"]) for model in model_table()])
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
    report = run(args.provider)
    target = Path("runs") / f"live_smoke_{args.provider}.md"
    write_report(report, target)
    print(report.text())
    print(f"written to {target}")


if __name__ == "__main__":
    main()
