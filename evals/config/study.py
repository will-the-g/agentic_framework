"""The settings of the study, and the hash that goes into every record."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

STUDY_PATH = Path(__file__).resolve().parent / "study.yaml"
LONG_TRACK_PATH = Path(__file__).resolve().parent / "long_track.yaml"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def load_study(path: Path | None = None) -> dict[str, Any]:
    """The settings of the study."""
    target = path if path is not None else STUDY_PATH
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the study file does not hold a mapping")
    return data


def long_track(path: Path | None = None) -> dict[str, Any]:
    """The knobs of the long track: how big its instances are and when its change fires.

    They are in a file of their own, and not in the settings of the study: the
    live stages of a round are recorded with the hash of the study, and the
    knobs of the long track do not belong to the hash of a round that ran
    without them.
    """
    target = path if path is not None else LONG_TRACK_PATH
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the long track file does not hold a mapping")
    return dict(data.get("long_track", {}))


def study_hash(study: dict[str, Any]) -> str:
    """The hash of the settings: every record says which settings produced it."""
    text = json.dumps(study, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_sizes(study: dict[str, Any]) -> dict[str, dict[str, int]]:
    """The recorded size of each prompt block, and the size it has now."""
    prompts = study.get("prompts", {})
    sizes: dict[str, dict[str, int]] = {}
    for name, row in prompts.items():
        text = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
        sizes[name] = {
            "chars": len(text),
            "words": len(text.split()),
            "recorded_chars": int(dict(row).get("chars", 0)),
        }
    return sizes


def tool_shape() -> str:
    """The shape of the state tool the model is offered.

    The environment wins over the settings, so a run can try a shape without
    changing the study.
    """
    chosen = os.environ.get("STATEKERNEL_TOOL_SHAPE")
    if chosen:
        return chosen
    return str(load_study().get("study", {}).get("tool_shape", "flat"))


def models() -> list[dict[str, Any]]:
    """The models of the table, as plain data."""
    path = Path(__file__).resolve().parent / "models.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    rows = data.get("models", []) if isinstance(data, dict) else []
    return [dict(row) for row in rows]


def model_row(name: str) -> dict[str, Any]:
    """The row of a model of the table."""
    for row in models():
        if str(row.get("name")) == name:
            return row
    raise ValueError(f"unknown model: {name}")


def generate_settings(name: str = "minimax") -> dict[str, Any]:
    """The settings of the calls of a run: the study's, with the model's over them.

    The study holds the settings the round runs with, and a model of the table
    may over them: the calibration of a model says what it was measured to be
    good at.
    """
    settings = dict(load_study().get("study", {}).get("generate", {}))
    row = model_row(name)
    for key in ("max_output_tokens", "reasoning_effort", "temperature", "max_retries"):
        if key in row:
            settings[key] = row[key]
    if "max_connections" not in settings:
        settings["max_connections"] = 4
    return settings


def reasoning_in_output(name: str) -> bool:
    """True when the provider counts the reasoning inside the completion.

    Both providers the study uses fold the reasoning into the completion: the
    OpenAI-compatible one reports it as a detail of the completion tokens, and
    the Google one adds the thoughts to the candidates. The total of a call is
    therefore the input, the cached input and the output, and the reasoning is
    a part of the output and not a part on top of it.
    """
    row = model_row(name)
    return bool(row.get("reasoning_in_output", True))


def model_name_of(model: str) -> str:
    """The name of the model of the table a model string names.

    The strings of the providers carry the provider, and the provider of a model
    of the table is its own name in the string, so the settings of the model are
    found. A string of no model of the table falls back to the model the study
    runs.
    """
    for row in models():
        provider = str(row.get("provider", ""))
        if provider and model.startswith(f"{provider}/"):
            return str(row.get("name"))
    return "minimax"
