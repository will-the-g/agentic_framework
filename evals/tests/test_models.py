"""Guarantee: the models of the table are the ones the provider recommends.

Guarantees guarded here:
- no model runs at a temperature of 0.0 without an explicit override;
- every model names the environment variables it reads.
"""

from __future__ import annotations

from config.study import models

OVERRIDE = "temperature_override"


def test_no_model_runs_at_a_temperature_of_zero() -> None:
    for model in models():
        if model.get(OVERRIDE):
            continue
        assert float(model.get("temperature", 0.0)) > 0.0, model["name"]


def test_every_model_names_its_environment() -> None:
    for model in models():
        assert model.get("model_env")
        assert model.get("api_key_env")
        assert model.get("provider")
        assert model.get("reasoning_effort")
        assert int(model.get("max_output_tokens", 0)) > 0


def test_the_models_are_the_two_arms_of_the_study() -> None:
    names = [str(model["name"]) for model in models()]

    assert names == ["minimax", "gemini"]
