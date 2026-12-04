"""The settings of the study, and the hash that goes into every record."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

STUDY_PATH = Path(__file__).resolve().parent / "study.yaml"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def load_study(path: Path | None = None) -> dict[str, Any]:
    """The settings of the study."""
    target = path if path is not None else STUDY_PATH
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("the study file does not hold a mapping")
    return data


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
