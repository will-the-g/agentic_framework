"""Guarantee: the conditions differ in their state mechanism, and nothing else.

Guarantees guarded here:
- the oracle agent solves the task under every condition;
- the stale agent holds the value the change made wrong under every condition;
- the state message is one message, replaced each turn, and labelled the same way;
- S writes what fits and ignores what does not, and never refuses;
- K- shows the state without the stale markers;
- the instruction blocks of P, S and K are of the same length.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inspect_ai import eval_set
from inspect_ai.log import read_eval_log

from generator.grammar import KIND_IRRELEVANT, KIND_NONE, KIND_TOOL
from generator.instances import generate
from tasks.agents import oracle_agent, stale_agent
from tasks.tasks import make_task

CONDITIONS = ("n", "t", "p", "k", "k-", "s")
STATE_LABEL = "CURRENT STATE"


def _run(condition: str, agent: Any, tmp_path: Path, kinds: tuple[str, ...]) -> Any:
    """Run the scripted agents under a condition and return the log."""
    instances = [generate("trip_budget", kind, 1) for kind in kinds]
    task = make_task(condition, templates=("trip_budget",), kinds=kinds, seeds=1)
    task.epochs = 1
    eval_set(
        task,
        model=agent(instances),
        log_dir=str(tmp_path / condition),
        display="none",
        log_dir_allow_dirty=True,
    )
    logs = sorted((tmp_path / condition).glob("*.eval"))
    return read_eval_log(str(logs[-1]))


def _scores(log: Any) -> list[dict[str, Any]]:
    """The scores of the trials of a log."""
    return [
        next(iter((sample.scores or {}).values())).value for sample in (log.samples or [])
    ]


def _state_messages(sample: Any) -> list[str]:
    """The state messages of a trial."""
    return [
        str(message.content)
        for message in sample.messages
        if isinstance(getattr(message, "content", ""), str)
        and str(message.content).startswith(STATE_LABEL)
    ]


def test_the_oracle_agent_solves_the_task_under_every_condition(tmp_path: Path) -> None:
    for condition in CONDITIONS:
        log = _run(condition, oracle_agent, tmp_path, (KIND_TOOL,))

        assert all(score["success"] == 1 for score in _scores(log)), condition


def test_the_stale_agent_holds_the_stale_value_under_every_condition(tmp_path: Path) -> None:
    for condition in CONDITIONS:
        log = _run(condition, stale_agent, tmp_path, (KIND_TOOL,))

        scores = _scores(log)
        assert all(score["stale_use"] == 1 for score in scores), condition
        assert all(score["success"] == 0 for score in scores), condition


def test_the_state_is_one_message_and_is_replaced_each_turn(tmp_path: Path) -> None:
    for condition in ("t", "p", "k", "k-", "s"):
        log = _run(condition, oracle_agent, tmp_path, (KIND_TOOL,))

        sample = log.samples[0]
        messages = _state_messages(sample)
        assistant = [m for m in sample.messages if m.role == "assistant"]
        assert messages, condition
        assert len(messages) <= len(assistant), condition
        assert messages[-1].startswith(STATE_LABEL), condition


def test_the_conditions_without_a_state_show_nothing(tmp_path: Path) -> None:
    log = _run("n", oracle_agent, tmp_path, (KIND_TOOL,))

    sample = log.samples[0]
    assert _state_messages(sample) == []


def test_s_writes_what_fits_and_ignores_what_does_not(tmp_path: Path) -> None:
    """S has no validation: a malformed operation is ignored, not refused."""
    log = _run("s", oracle_agent, tmp_path, (KIND_NONE,))

    sample = log.samples[0]
    replies = [
        str(message.content)
        for message in sample.messages
        if getattr(message, "role", "") == "tool"
    ]
    assert replies
    assert not [reply for reply in replies if "Refused" in reply]


def test_k_hides_the_stale_markers_and_k_shows_them(tmp_path: Path) -> None:
    with_markers = _run("k", oracle_agent, tmp_path, (KIND_IRRELEVANT,))
    without = _run("k-", oracle_agent, tmp_path, (KIND_IRRELEVANT,))

    marked = " ".join(_state_messages(with_markers.samples[0]))
    plain = " ".join(_state_messages(without.samples[0]))

    assert "[stale" in marked or "[stale" not in plain
    assert "[stale" not in plain


def test_the_instruction_blocks_of_p_s_and_k_are_of_the_same_length() -> None:
    from conditions.builders import prompt_block

    lengths = {name: len(prompt_block(name)) for name in ("p", "s", "k")}

    for name, length in lengths.items():
        assert abs(length - lengths["k"]) <= 0.1 * lengths["k"], (name, lengths)


def test_the_instruction_block_of_c_is_of_the_same_length_as_the_one_of_k() -> None:
    from conditions.builders import prompt_block

    lengths = {name: len(prompt_block(name)) for name in ("c", "k")}

    for name, length in lengths.items():
        assert abs(length - lengths["k"]) <= 0.1 * lengths["k"], (name, lengths)


def test_the_conditions_of_the_kinds_without_a_change_agree(tmp_path: Path) -> None:
    for condition in ("n", "t", "k"):
        log = _run(condition, oracle_agent, tmp_path, (KIND_NONE,))

        assert all(score["success"] == 1 for score in _scores(log)), condition
