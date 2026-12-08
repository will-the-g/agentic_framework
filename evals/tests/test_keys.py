"""Guarantee: a run rotates between the keys of the provider.

Guarantees guarded here:
- the environment file may hold any number of keys, and they are read in order;
- a key that the provider refuses is spent, and the run moves to the next one;
- when every key is spent the run says so;
- the key of a run is the one the provider reads.
"""

from __future__ import annotations

import os

import pytest

from config.env import Keys, api_keys, use_api_key


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The keys of the tests do not touch the ones of the owner."""
    for name in list(os.environ):
        if name.startswith("MINIMAX_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MINIMAX_API_KEY", "first")


def test_one_key_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "one")

    assert api_keys() == ("one",)


def test_many_keys_are_read_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "one")
    monkeypatch.setenv("MINIMAX_API_KEY_1", "two")
    monkeypatch.setenv("MINIMAX_API_KEY_2", "three")

    assert api_keys() == ("one", "two", "three")


def test_a_gap_in_the_numbering_ends_the_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "one")
    monkeypatch.setenv("MINIMAX_API_KEY_1", "two")
    monkeypatch.setenv("MINIMAX_API_KEY_3", "four")

    assert api_keys() == ("one", "two")


def test_no_key_is_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)

    assert api_keys() == ()


def test_the_run_moves_to_the_next_key() -> None:
    keys = Keys(("one", "two", "three"))

    assert keys.current() == "one"
    assert keys.rotate()
    assert keys.current() == "two"
    assert keys.rotate()
    assert keys.current() == "three"


def test_a_run_without_a_key_says_so() -> None:
    keys = Keys(())

    assert keys.current() == ""
    assert not keys.rotate()
    assert not keys.exhausted()


def test_a_run_that_spent_every_key_says_so() -> None:
    keys = Keys(("one", "two"))

    assert keys.rotate()
    assert not keys.rotate()
    assert keys.exhausted()


def test_the_key_of_a_run_is_the_one_the_provider_reads() -> None:
    use_api_key("MINIMAX", "the-key")

    assert os.environ["MINIMAX_API_KEY"] == "the-key"


def test_a_refused_key_is_not_used_again() -> None:
    keys = Keys(("one", "two"))

    keys.rotate()

    assert keys.current() == "two"
    assert keys.spent == [0]
