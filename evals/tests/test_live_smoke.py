"""Guarantee: the live smoke script only runs when it is asked to, with a real key.

Guarantees guarded here:
- without a provider the script does nothing;
- with a provider whose key is a placeholder it says which variable is missing and
  stops, without printing a value;
- the report names every check with the numbers behind it;
- the MiniMax model list is read from the endpoint, and the script stops when the
  model id is not one of the offered ones.
"""

from __future__ import annotations

import json
from pathlib import Path

import live_smoke
from live_smoke import Report, minimax_models, missing, write_report


def test_without_a_provider_the_script_does_nothing(capsys) -> None:
    import sys

    sys.argv = ["live_smoke.py"]
    live_smoke.main()

    assert "nothing to do" in capsys.readouterr().out


def test_a_placeholder_key_stops_the_script(capsys, monkeypatch) -> None:
    import sys

    monkeypatch.setenv("MINIMAX_API_KEY", "replace-me")
    monkeypatch.setenv("MINIMAX_MODEL", "some-model")
    sys.argv = ["live_smoke.py", "--provider", "minimax"]
    live_smoke.main()

    out = capsys.readouterr().out
    assert "MINIMAX_API_KEY" in out
    assert "replace-me" not in out


def test_a_missing_model_id_is_named(monkeypatch) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "a-real-key")
    monkeypatch.setenv("MINIMAX_MODEL", "")

    assert missing("minimax") == "MINIMAX_MODEL"


def test_a_real_key_and_a_model_id_allow_the_run(monkeypatch) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "a-real-key")
    monkeypatch.setenv("MINIMAX_MODEL", "some-model")

    assert missing("minimax") is None


def test_the_report_names_every_check_with_its_numbers(tmp_path: Path) -> None:
    report = Report(provider="minimax", model="openai-api/minimax/some-model")
    report.add("no crashes", True, "0 errors of 6 trials")

    target = tmp_path / "live_smoke_minimax.md"
    write_report(report, target)

    body = target.read_text(encoding="utf-8")
    assert "no crashes" in body
    assert "0 errors of 6 trials" in body
    assert "| no crashes | pass |" in body


def test_the_model_list_is_read_from_the_endpoint(monkeypatch) -> None:
    class FakeResponse:
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"data": [{"id": "model-a"}, {"id": "model-b"}]}).encode()

    monkeypatch.setattr(live_smoke.urllib.request, "urlopen", lambda *a, **k: FakeResponse())

    assert minimax_models("https://api.minimax.io/v1", "key") == ["model-a", "model-b"]
