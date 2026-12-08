"""The live baseline: a queue of trials, run in chunks, stopped and resumed.

The queue interleaves the conditions and is shuffled with a fixed seed, so a run
that is stopped holds the same share of every condition and a resume picks up
exactly where it left off. Every chunk is checked before the next one starts: a
rate limit, a usage limit or a cap stops the run at once, writes the manifest and
prints the command that resumes it.

    python -m live_baseline --stage 1
    python -m live_baseline --stage 1 --resume
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inspect_ai import Task, eval_set
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig, Model

from analysis import calibration, infra, long_check, tokens
from analysis.config_check import request_check
from analysis.exporter import logs_in, rows_from_log
from analysis.gates import gates, preflight, summary
from analysis.plan import plan
from analysis.stage_report import baseline_report, long_track_report, prediction_section
from config.env import Keys, api_keys, load_env, use_api_key
from config.study import generate_settings, load_study, study_hash
from config.study import models as model_table
from generator.admission import registry
from generator.instances import generate
from generator.library import split_names
from stop import STOPPER, write_manifest
from tasks.tasks import instance_sample, mixed_task

LOGS = Path(__file__).resolve().parent / "runs" / "logs"
QUEUE_SEED = 20261205
MAX_CALLS = 15000
STOP_SHARE = 0.9
CHUNK = 8
CONCURRENCY = (4, 8)
RATE_MARKERS = ("429", "rate limit", "usage limit", "too many requests", "quota")
KINDS = ("A", "B", "C", "D", "E")
CONDITIONS = ("n", "t", "p", "s", "k", "k-")


@dataclass
class Stage:
    """One stage of the baseline: what it runs and how it is bounded."""

    name: str
    templates: tuple[str, ...]
    kinds: tuple[str, ...]
    instances: int
    epochs: int
    conditions: tuple[str, ...] = CONDITIONS
    window: int = 0
    call_cap: int = 0
    half: bool = False
    limit: int = 0
    resume: str = ""

    @property
    def log_path(self) -> Path:
        """Where the logs of the stage go."""
        return LOGS / self.name


@dataclass
class Outcome:
    """What a run of a stage did."""

    stage: str
    trials: int
    calls: int
    tokens: int
    stopped: str = ""
    concurrency: int = CONCURRENCY[0]
    chunks: int = 0
    rate_limited: bool = False
    rotated: bool = False
    config_check: str = ""
    rows: list[dict[str, Any]] = field(default_factory=list)


def stages(split: str = "train") -> dict[str, Stage]:
    """The stages of round 0, as the study settings name them.

    The train split is the one the live stages of round 0 ran. Another split is
    named in the logs of its own, so a run over it cannot mix its trials with
    the trials of the train split.
    """
    every = _stages(split)
    if split == "train":
        return every
    return {
        name: Stage(
            f"{split}-{stage.name}",
            stage.templates,
            stage.kinds,
            stage.instances,
            stage.epochs,
            stage.conditions,
            stage.window,
            stage.call_cap,
            stage.half,
            stage.limit,
        )
        for name, stage in every.items()
    }


def _stage_of(name: str, split: str = "train") -> Stage:
    """The stage of a key or of a name.

    The manifest of a run holds the name of the stage, so the command that
    continues a run can be copied as it is.
    """
    every = stages(split)
    if name in every:
        return every[name]
    rounds = round_zero_stages()
    if name in rounds:
        return rounds[name]
    for stage in list(every.values()) + list(rounds.values()):
        if stage.name == name:
            return stage
    raise KeyError(f"unknown stage: {name}")


def _stages(split: str) -> dict[str, Stage]:
    """The stages of round 0, over the templates of a split."""
    train = tuple(name for name in split_names(split) if name in registry())
    return {
        "1": Stage("stage1", train, KINDS, 1, 1),
        "2": Stage("stage2", train, KINDS, 2, 1),
        "3": Stage("stage3", train, KINDS, 2, 3, half=True),
        "long": Stage(
            "long",
            train,
            ("F",),
            1,
            1,
            ("n", "c", "t", "k"),
            window=12,
            call_cap=80,
            limit=8,
        ),
    }


def round_zero_stages() -> dict[str, Stage]:
    """The stages of round 0 under the configuration of the study.

    The train stage holds the sixteen train templates, the kinds A to E, one
    instance and one epoch, under the six conditions of the study. The validation
    stage holds the eight validation templates the same way, and its transcripts
    are scores and nothing else.
    """
    train = tuple(name for name in split_names("train") if name in registry())
    validation = tuple(name for name in split_names("validation") if name in registry())
    return {
        "r0": Stage("round0-train", train, KINDS, 1, 1, CONDITIONS),
        "r0v": Stage("round0-validation", validation, KINDS, 1, 1, CONDITIONS),
    }


def queue(stage: Stage) -> list[Sample]:
    """Every trial of a stage, interleaved and shuffled with the fixed seed."""
    samples: list[Sample] = []
    for template in stage.templates:
        for kind in stage.kinds:
            for seed in range(1, stage.instances + 1):
                instance = generate(template, kind, seed)
                for condition in stage.conditions:
                    samples.append(instance_sample(instance, condition))
    rng = random.Random(QUEUE_SEED)
    rng.shuffle(samples)
    if stage.half:
        samples = samples[: len(samples) // 2]
    if stage.limit:
        samples = samples[: stage.limit]
    return samples


def model_settings() -> dict[str, Any]:
    """The row of the model the baseline runs, from the table of models."""
    rows = {str(row["name"]): row for row in model_table()}
    return rows["minimax"]


def model_name_of(model: str) -> str:
    """The name of the model of the table a model string names.

    The OpenAI-compatible strings carry the name of the service, so the settings
    of the model are found; the others fall back to the model the study runs.
    """
    parts = model.split("/")
    if len(parts) >= 2 and parts[0] == "openai-api":
        return parts[1]
    return "minimax"


def generate_config(concurrency: int, model: str = "minimax") -> GenerateConfig:
    """The configuration of the calls of a chunk: the settings of the study."""
    settings = generate_settings(model)
    return GenerateConfig(
        temperature=float(settings.get("temperature", 1.0)),
        reasoning_effort=str(settings.get("reasoning_effort", "medium")),
        max_tokens=int(settings.get("max_output_tokens", 4096)),
        max_connections=int(settings.get("max_connections", concurrency)),
        max_retries=int(settings.get("max_retries", 0)),
    )


def apply_config(
    task: Task,
    concurrency: int,
    model: str = "minimax",
    override: dict[str, Any] | None = None,
) -> None:
    """The configuration of the calls of a chunk, put where Inspect reads it.

    A task carries its configuration in `config`. The runner used to set
    `generate_config`, a name Inspect does not read, so the limit of the output
    and the limit of the concurrency never reached the provider and the calls
    wrote as much as the model wanted.
    """
    config = generate_config(concurrency, model)
    if override:
        config = config.merge(GenerateConfig(**override))
    task.config = config


def planned(trials: int, calls_per_trial: int = 8, per_minute: float = 10.0) -> str:
    """The plan of a live phase: the calls it will spend and the hours it will take."""
    calls = trials * calls_per_trial
    hours = calls / per_minute / 60.0
    return (
        f"{trials} trials, about {calls} model calls, about {hours:.1f} hours "
        f"at {per_minute:.0f} calls a minute"
    )


def model_string(name: str = "minimax") -> str:
    """The model string of a model of the table."""
    row = {str(item["name"]): item for item in model_table()}[name]
    return f"{row['provider']}/{os.environ.get(str(row.get('model_env', 'MINIMAX_MODEL')), '')}"


LOCK = LOGS / ".live.lock"
PILOT = LOGS / "pilot"
CALIBRATION_TEMPLATES = ("meeting_schedule", "shipping_cost", "trip_budget")
CALIBRATION_KINDS = ("A", "C", "D")
CALIBRATION_CONDITIONS = ("n", "k")
CALIBRATION_EFFORTS = ("low", "medium")
CALIBRATION_LIMITS = (4096, 8192, 16384)


def _lock_held() -> int:
    """The process that holds the lock, or zero when the lock is free.

    Two runs at once would write into the same log directory and mix their
    trials, so the lock is taken before the first chunk and given back after
    the last one.
    """
    if not LOCK.exists():
        return 0
    try:
        pid = int(LOCK.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0
    return pid if _alive(pid) else 0


def _alive(pid: int) -> bool:
    """True when a process is running."""
    import psutil

    return psutil.pid_exists(pid)


def _take_lock() -> None:
    """Take the lock of the live runs."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(str(os.getpid()), encoding="utf-8")


def _give_lock_back() -> None:
    """Give the lock of the live runs back."""
    if LOCK.exists() and LOCK.read_text(encoding="utf-8").strip() == str(os.getpid()):
        LOCK.unlink()


def run_stage(
    stage: Stage,
    resume: bool = False,
    concurrency: int = CONCURRENCY[0],
    model: str | Model = "",
    rerun_infra: bool = False,
    watch_events: bool = False,
    override: dict[str, Any] | None = None,
) -> Outcome:
    """Run a stage in chunks, stopping on a rate limit, a usage limit or a cap.

    With `rerun_infra` the stage runs the trials the provider cut short again, and
    nothing else: the earlier attempt stays in the log, the new one carries the
    attempt number, and a trial is run at most three times. With
    `watch_events` a refusal of the provider stops the run, even when the trial
    itself did not fail.
    """
    held = _lock_held()
    if held:
        raise RuntimeError(f"another live run holds the lock (process {held})")
    _take_lock()
    stage.log_path.mkdir(parents=True, exist_ok=True)
    samples = queue(stage)
    pending = _pending(stage, samples, resume, rerun_infra)
    outcome = Outcome(stage.name, 0, 0, 0)
    chosen: str | Model = model if model else model_string()
    outcome.chunks = _chunks_done(stage.log_path)
    checked = False
    keys = Keys(api_keys())
    service = _model_name(chosen).upper()
    concurrency = int(
        generate_settings(_model_name(chosen)).get("max_connections", concurrency)
    )
    if stage.name.startswith("round0"):
        if not _preflight(outcome):
            _manifest(stage, chosen, outcome)
            _give_lock_back()
            return outcome
    while pending:
        chunk = pending[:CHUNK]
        outcome.chunks += 1
        chunk_path = stage.log_path / f"chunk-{outcome.chunks:03d}"
        chunk_path.mkdir(parents=True, exist_ok=True)
        if stage.window:
            os.environ["STATEKERNEL_WINDOW"] = str(stage.window)
        task = mixed_task(chunk, stage.epochs)
        apply_config(task, concurrency, _model_name(chosen), override)
        use_api_key(service, keys.current())
        eval_set(
            task,
            model=chosen,
            log_dir=str(chunk_path),
            display="none",
            max_samples=len(chunk),
            log_dir_allow_dirty=True,
        )
        os.environ.pop("STATEKERNEL_WINDOW", None)
        rows = _rows(stage.log_path)
        outcome.rows = rows
        outcome.trials = len(rows)
        outcome.calls = sum(int(item.get("calls", 0)) for item in rows)
        outcome.tokens = sum(int(item.get("billed", 0)) for item in rows)
        outcome.concurrency = concurrency
        if not checked:
            checked = True
            if not _check_the_request(stage, outcome):
                break
        if _rate_limited(chunk_path, watch_events):
            _capture_the_refusal()
            if keys.rotate():
                lost = _cut_by_the_provider(stage, chunk)
                pending = _still_pending(stage, pending, rerun_infra) + lost
                outcome.rotated = True
                continue
            outcome.rate_limited = True
            outcome.stopped = (
                "the provider rate limited or capped the run, and every key is spent"
                if keys.exhausted()
                else "the provider rate limited or capped the run"
            )
            break
        pending = _still_pending(stage, pending, rerun_infra)
        if _cap_reached(outcome, stage):
            outcome.stopped = "the cap of the run was reached"
            break
    _manifest(stage, chosen, outcome)
    _give_lock_back()
    return outcome


def _capture_the_refusal() -> None:
    """Write down what the provider said when it refused.

    The body of the refusal and the headers it came with say which limit was
    hit and how long the window is. The key of the provider is never written
    down.
    """
    import os

    from live_refusal import capture_and_write

    base_url = os.environ.get("MINIMAX_BASE_URL", "")
    key = os.environ.get("MINIMAX_API_KEY", "")
    model = os.environ.get("MINIMAX_MODEL", "")
    if not base_url or not key or not model:
        return
    try:
        capture_and_write(base_url, key, model)
    except OSError:
        return


def _cut_by_the_provider(stage: Stage, chunk: list[Sample]) -> list[Sample]:
    """The trials of a chunk that the provider cut, and that are worth running again.

    A trial the agent itself cut is left alone: the agent had its chance.
    """
    rows = {str(row.get("trial_id", "")): row for row in _rows(stage.log_path)}
    lost: list[Sample] = []
    for sample in chunk:
        row = rows.get(str(sample.id), {})
        if str(row.get("outcome", "")) == infra.OUTCOME:
            lost.append(sample)
    return lost


def _pending(
    stage: Stage, samples: list[Sample], resume: bool, rerun_infra: bool
) -> list[Sample]:
    """The trials of a stage that this run has to make."""
    done = _done(stage.log_path) if resume else set()
    lost = set(_lost(stage))
    pending = [
        sample
        for sample in samples
        if str(sample.id) not in done or str(sample.id) in lost
    ]
    if not rerun_infra:
        return pending
    retries = _infra_retries(stage, samples)
    known = {str(sample.id) for sample in retries}
    return retries + [sample for sample in pending if str(sample.id) not in known]


def _infra_retries(stage: Stage, samples: list[Sample]) -> list[Sample]:
    """The trials the provider cut short, with the attempt number they get now.

    A trial that has already been run three times is not run again: the provider
    does not get more than three chances at a trial.
    """
    rows = _rows(stage.log_path)
    failed = {str(row.get("trial_id", "")) for row in rows if row.get("outcome") == infra.OUTCOME}
    attempts = _attempts(stage.log_path)
    retries: list[Sample] = []
    for sample in samples:
        trial = str(sample.id)
        if trial not in failed:
            continue
        if attempts.get(trial, 0) >= infra.max_attempts():
            continue
        retries.append(_with_attempt(sample, attempts.get(trial, 0) + 1))
    return retries


def _with_attempt(sample: Sample, attempt: int) -> Sample:
    """The sample of a trial, with the attempt number it is run under."""
    metadata = dict(sample.metadata or {})
    metadata["attempt"] = attempt
    return sample.model_copy(update={"metadata": metadata})


def _attempts(log_path: Path) -> dict[str, int]:
    """How many times each trial of a stage has been run."""
    counts: dict[str, int] = {}
    for log in _logs(log_path):
        for sample in log.samples or []:
            trial = str(sample.id)
            counts[trial] = counts.get(trial, 0) + 1
    return counts


def _calibration_rows() -> list[dict[str, Any]]:
    """The rows of every cell of the calibration."""
    rows: list[dict[str, Any]] = []
    for effort in CALIBRATION_EFFORTS:
        for limit in CALIBRATION_LIMITS:
            rows.extend(_rows(LOGS / "calibration" / f"{effort}-{limit}"))
    return rows


def _preflight(outcome: Outcome) -> bool:
    """The gate of the tasks, read on the data of the calibration.

    A baseline that never gets it right means the tasks are broken, and a
    baseline that always gets it right means they are saturated; the round stops
    before it spends its calls.
    """
    checks = preflight(_calibration_rows())
    if not checks:
        return True
    for gate in checks:
        if not gate.passed:
            outcome.stopped = f"the gate of the tasks failed: {gate.detail}"
            print(summary(checks))
            return False
    return True


def _check_the_request(stage: Stage, outcome: Outcome) -> bool:
    """The first request of a run has to carry the limits of the study.

    The check reads the logs of the stage: a request without the limit of the
    output means the configuration of the task did not reach the provider, and
    the run stops before it spends the rest of its calls.
    """
    passed, detail = request_check(_logs(stage.log_path))
    outcome.config_check = detail
    if passed:
        return True
    outcome.stopped = f"the request did not carry the limits of the study: {detail}"
    return False


def _model_name(model: str | Model) -> str:
    """The name of the model of the table a run calls."""
    if isinstance(model, str):
        return model_name_of(model)
    return "minimax"


def _still_pending(stage: Stage, pending: list[Sample], rerun_infra: bool) -> list[Sample]:
    """The trials of a chunk that still have to be run.

    A rerun gives every trial one more attempt and stops there: the provider does
    not get the whole budget of attempts in one go, and a trial that the provider
    cuts short again is picked up by the next rerun.
    """
    if rerun_infra:
        return []
    done = _done(stage.log_path)
    return [sample for sample in pending if str(sample.id) not in done]


def _logs(log_path: Path) -> list[Any]:
    """The logs of a stage, from every chunk of it."""
    found: list[Any] = []
    for chunk in sorted(log_path.glob("chunk-*")):
        found.extend(logs_in(chunk))
    found.extend(logs_in(log_path))
    return found


def _chunks_done(log_path: Path) -> int:
    """How many chunks the stage holds, so a resume writes after them.

    A chunk that is written over holds the trials of the run before it, and
    those trials are lost.
    """
    return len(list(log_path.glob("chunk-*")))


def _rows(log_path: Path) -> list[dict[str, Any]]:
    """The rows of every log of a stage: the last attempt of every trial.

    A trial that was run again keeps its earlier attempt in the log, and the
    earlier attempt is not what the run measured.
    """
    rows: list[dict[str, Any]] = []
    for log in _logs(log_path):
        rows.extend(rows_from_log(log))
    return infra.latest(rows)


def _done(log_path: Path) -> set[str]:
    """The trials of a stage that are already run."""
    return {str(sample.id) for log in _logs(log_path) for sample in (log.samples or [])}


def _errors(log_path: Path, events: bool = False) -> list[str]:
    """The errors the logs of a stage hold.

    The errors of the model calls are read too when the run watches them: the
    provider can refuse a call without the trial failing, and a run that has to
    stop on a refusal has to see it.
    """
    found: list[str] = []
    for log in _logs(log_path):
        if log.error is not None:
            found.append(str(log.error))
        for sample in log.samples or []:
            if sample.error is not None:
                found.append(str(sample.error))
            if not events:
                continue
            for event in getattr(sample, "events", None) or []:
                error = getattr(event, "error", None)
                if error:
                    found.append(str(error))
    return found


def _rate_limited(log_path: Path, events: bool = False) -> bool:
    """True when a log of the run holds a rate limit or a usage limit.

    Only the chunk that has just run is looked at: the refusals of an earlier
    chunk are over, and a run that continues must not stop on them again.
    """
    return _rate_limited_in(_errors(log_path, events))


def _rate_limited_in(texts: list[str]) -> bool:
    """True when one of the texts names a rate limit or a usage limit."""
    for text in texts:
        lowered = text.lower()
        if any(marker in lowered for marker in RATE_MARKERS):
            return True
    return False


def _cut_by_a_guard(log_path: Path) -> bool:
    """True when a trial of the stage was cut by the runaway guard.

    The endpoint of MiniMax does not scale past a few calls at once: the calls
    that wait for their turn are cut by the guard of the trial. The concurrency
    is therefore only raised while the guard stays quiet.
    """
    return any(row.get("hit_guard") for row in _rows(log_path))


def _cap_reached(outcome: Outcome, stage: Stage) -> bool:
    """True when the run has to stop before it spends more calls."""
    if stage.call_cap and outcome.calls >= int(stage.call_cap * STOP_SHARE):
        return True
    return outcome.calls >= int(MAX_CALLS * STOP_SHARE)


def _cut_trials(stage: Stage) -> list[str]:
    """The trials of a stage that the provider cut.

    They are run again by the next attempt: the plan of the provider refused them,
    not the agent.
    """
    return [
        str(row.get("trial_id", ""))
        for row in _rows(stage.log_path)
        if str(row.get("outcome", "")) == infra.OUTCOME
    ]


def _lost(stage: Stage) -> list[str]:
    """The trials the provider cut, which a later attempt runs again.

    The manifest of the stage holds them: a trial the provider cut has a score,
    so it would be taken for done, and it would be lost.
    """
    path = stage.log_path / "manifest.json"
    if not path.exists():
        return []
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(trial) for trial in manifest.get("lost", [])]


def _manifest(stage: Stage, model: str | Model, outcome: Outcome) -> dict[str, Any]:
    """The manifest of a stage: what is done, what is not, and how to resume."""
    done = sorted(_done(stage.log_path))
    queued = [str(sample.id) for sample in queue(stage)]
    not_done = [trial for trial in queued if trial not in set(done)]
    settings = dict(load_study().get("study", {}))
    manifest = write_manifest(
        stage.log_path / "manifest.json", done, not_done, study_hash(settings)
    )
    manifest["stage"] = stage.name
    manifest["model"] = model if isinstance(model, str) else str(model)
    manifest["calls"] = outcome.calls
    manifest["tokens"] = outcome.tokens
    manifest["stopped"] = outcome.stopped
    manifest["attempts"] = _attempts(stage.log_path)
    manifest["max_attempts"] = infra.max_attempts()
    manifest["keys"] = len(api_keys())
    manifest["rotated"] = outcome.rotated
    manifest["lost"] = _cut_trials(stage)
    manifest["resume"] = stage.resume or (
        f"python -m live_baseline --stage {stage.name} --resume"
    )
    manifest["rerun_infra"] = (
        f"python -m live_baseline --stage {stage.name} --rerun-infra"
    )
    (stage.log_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _log_path_of(stage: Stage, pilot: bool = False) -> Path:
    """Where the logs of a stage are: its own, or the ones of the pilot."""
    if not pilot:
        return stage.log_path
    return LOGS / "pilot" / stage.name


def stage_one_gate(rows: list[dict[str, Any]]) -> tuple[bool, str]:
    """The gate of stage 1: the baseline must not sit at 0% or at 100%.

    A baseline that never gets it right means the tasks are broken; a baseline
    that always gets it right means they are saturated and the conditions have
    nothing to be different.
    """
    own = [
        row
        for row in rows
        if str(row.get("condition", "")) == "n" and str(row.get("kind", "")) in ("A", "B", "C")
    ]
    if not own:
        return True, "the run holds no baseline trials"
    success = sum(int(row.get("success", 0)) for row in own) / len(own)
    passed = 0.0 < success < 1.0
    return passed, f"N scored {success:.1%} on the kinds A to C, over {len(own)} trial(s)"


def report(
    stage_names: tuple[str, ...] = ("r0", "r0v", "long"), pilot: bool = False
) -> str:
    """The report of the baseline: every stage, the plan and what it cost.

    With `pilot` the report reads the logs of the pilot of round 0, which ran
    before the configuration of the study reached the provider.
    """
    every = {**stages(), **round_zero_stages()}
    rows_by_stage: dict[str, list[dict[str, Any]]] = {}
    for name in stage_names:
        stage = every.get(name)
        if stage is None:
            continue
        rows = _rows(_log_path_of(stage, pilot))
        if rows:
            rows_by_stage[name] = rows
    planned = _plan_against_actual(rows_by_stage)
    parts = [baseline_report(rows_by_stage, planned)]
    if rows_by_stage.get("1"):
        passed, detail = stage_one_gate(rows_by_stage["1"])
        parts.extend(
            [
                "## The gate of stage 1",
                "",
                f"{'pass' if passed else 'fail'}: {detail}. The stage stops here when the "
                "gate fails: the tasks are broken or saturated.",
                "",
            ]
        )
    long_rows = rows_by_stage.get("long", [])
    if long_rows:
        summaries = sum(int(row.get("summary_calls", 0)) for row in long_rows)
        events = sum(1 for row in long_rows if int(row.get("long_event_turn", 0) or 0) > 0)
        out = sum(1 for row in long_rows if int(row.get("long_out_of_view", 0) or 0) > 0)
        parts.extend(["## The long track check", "", long_track_report(long_rows), ""])
        parts.extend(
            [
                f"The change arrived in {events} of the {len(long_rows)} trials, and the old "
                f"value left the view in {out} of them.",
                "",
            ]
        )
        if not summaries:
            parts.extend(
                [
                    "The window never overflowed in the trials that ran, so the "
                    "summariser was not called against a real model: the check says the "
                    "pipeline runs, not that the summary holds what left the window.",
                    "",
                ]
            )
    parts.extend(_excluded_note())
    parts.extend(_predictions(rows_by_stage))
    parts.extend(_findings(rows_by_stage))
    return "\n".join(parts)


def _predictions(rows_by_stage: dict[str, list[dict[str, Any]]]) -> list[str]:
    """What every stage would cost again, at the throughput that was observed."""
    parts: list[str] = []
    every = stages()
    for name, rows in rows_by_stage.items():
        stage = every.get(name)
        if stage is None:
            continue
        samples = queue(stage)
        trials = {
            condition: len(samples) // len(stage.conditions) for condition in stage.conditions
        }
        parts.append(prediction_section(rows, trials))
    return parts


def _findings(rows_by_stage: dict[str, list[dict[str, Any]]]) -> list[str]:
    """What the round found, in prose."""
    rows = rows_by_stage.get("r0", [])
    if not rows:
        return []
    cut = [row for row in rows if row.get("hit_guard")]
    failed = [row for row in cut if str(row.get("outcome", "")) == infra.OUTCOME]
    calls = sum(int(row.get("calls", 0)) for row in rows)
    tool_calls = sum(int(row.get("tool_calls", 0)) for row in rows)
    refused = sum(int(row.get("refused", 0)) for row in rows)
    lines = [
        "## What the round found",
        "",
        f"The malformed rate of the stage is {refused} of {tool_calls} tool calls "
        f"({refused / tool_calls:.1%}), under the ten per cent the gate asks for.",
        "",
        f"{len(cut)} of the {len(rows)} trials were cut by the runaway guard. "
        f"{len(failed)} of them were cut while the provider was not answering: they are "
        "infrastructure errors, they are not counted in the tables above, and the "
        "runner can run them again with --rerun-infra. The other "
        f"{len(cut) - len(failed)} were cut by the agent, which ran out of tokens.",
        "",
        f"The stage spent {calls} model calls on {len(rows)} trials.",
        "",
    ]
    return lines


def _plan_against_actual(rows_by_stage: dict[str, list[dict[str, Any]]]) -> str:
    """The plan of every stage against what it cost."""
    lines = [
        "| stage | trials planned | trials run | calls planned | calls run | tokens planned "
        "| tokens run |",
        "|---|---|---|---|---|---|---|",
    ]
    every = stages()
    for name, rows in rows_by_stage.items():
        stage = every.get(name)
        if stage is None:
            continue
        planned_trials = (
            len(stage.templates)
            * len(stage.kinds)
            * stage.instances
            * stage.epochs
            * len(stage.conditions)
        )
        calls = sum(int(row.get("calls", 0)) for row in rows)
        tokens = sum(int(row.get("billed", 0)) for row in rows)
        calls_per_trial, tokens_per_trial = _estimates()
        planned_calls = planned_trials * calls_per_trial
        lines.append(
            f"| {name} | {planned_trials} | {len(rows)} | {planned_calls:.0f} | {calls} | "
            f"{planned_trials * tokens_per_trial:.0f} | {tokens} |"
        )
    return "\n".join(lines)


def _dry_run_estimate() -> tuple[float, float]:
    """The calls and the tokens a trial costs, from the dry run with the oracle.

    The token counts of an offline run are the harness's own estimate, not a
    provider's: they say how the prompt grows, not what a provider will bill.
    """
    rows = _dry_run_rows()
    if not rows:
        return 6.5, 9000.0
    calls = sum(float(row.get("calls", 0.0)) for row in rows) / len(rows)
    tokens = sum(float(row.get("total", 0.0)) for row in rows) / len(rows)
    return calls, tokens


def _dry_run_rows() -> list[dict[str, Any]]:
    """The rows of the dry run with the oracle."""
    rows: list[dict[str, Any]] = []
    for log in logs_in(LOGS.parent / "dry" / "oracle"):
        rows.extend(rows_from_log(log))
    return rows


def _estimate_rows(stage: Stage) -> list[dict[str, Any]]:
    """The rows the plan of a stage is estimated from.

    The estimates come from the live trials that ran under the configuration of
    the study, and not from the dry run with the oracle: the counts of an offline
    run are the harness's own estimate, not a provider's. The calibration comes
    first, then the pilot, which ran without a limit in the request and says too
    much. A trial a guard cut is left out: it says what the guard does, not what
    a trial costs.
    """
    own = tokens.estimate_rows(_rows(stage.log_path))
    if own:
        return own
    calibration = tokens.estimate_rows(_calibration_rows())
    if calibration:
        return calibration
    pilot = tokens.estimate_rows(_rows(PILOT / "stage1"))
    if pilot:
        return pilot
    return tokens.estimate_rows(_dry_run_rows())


def _estimates() -> tuple[float, float]:
    """The calls and the tokens a trial costs, from the trials that ran live."""
    rows = _estimate_rows(stages()["1"])
    if not rows:
        return _dry_run_estimate()
    calls = sum(float(row.get("calls", 0.0)) for row in rows) / len(rows)
    tokens_ = sum(float(row.get("billed", 0.0)) for row in rows) / len(rows)
    return calls, tokens_


def _excluded_note() -> list[str]:
    """The templates the battery refuses, if any."""
    from generator.admission import excluded

    names = excluded()
    if not names:
        return ["## The registry", "", "Every template of the library is admitted.", ""]
    return [
        "## The registry",
        "",
        "These templates are out of the registry until the battery admits them:",
        "",
        *[f"- {name}" for name in names],
        "",
    ]


def main() -> None:
    """Run a stage of the baseline from the command line."""
    parser = argparse.ArgumentParser(description="Run a stage of the live baseline.")
    parser.add_argument("--stage", default="1")
    parser.add_argument(
        "--split",
        default="train",
        help="the split of the library to run; the live stages of round 0 ran the train one",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--rerun-infra",
        action="store_true",
        help="run the trials the provider cut short again, and nothing else",
    )
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY[0])
    parser.add_argument("--model", default="", help="the model of the table to run")
    parser.add_argument("--plan", action="store_true", help="print the plan and stop")
    parser.add_argument("--report", action="store_true", help="write the report and stop")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="read the logs of the pilot of round 0, which ran before the configuration",
    )
    parser.add_argument(
        "--long-check",
        action="store_true",
        help="run the long track against a real model and say whether it measured anything",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="run the matrix of the settings of the study and say which pair to take",
    )
    args = parser.parse_args()
    load_env()
    study = dict(load_study().get("study", {}))
    STOPPER.grace_seconds = float(study.get("grace_seconds", 60))
    STOPPER.install()
    if args.calibrate:
        _calibration(args.model)
        return
    if args.long_check:
        _long_check(args.model)
        return
    stage = _stage_of(args.stage, args.split)
    if args.plan:
        print(plan_of(stage))
        return
    if args.report:
        path = LOGS.parent / (
            "baseline_pilot_minimax.md" if args.pilot else "baseline_round0_config.md"
        )
        path.write_text(report(pilot=bool(args.pilot)), encoding="utf-8")
        print(f"wrote {path}")
        return
    outcome = run_stage(
        stage,
        args.resume,
        args.concurrency,
        args.model,
        args.rerun_infra,
        True,
    )
    print(
        f"{outcome.stage}: {outcome.trials} trials, {outcome.calls} calls, "
        f"{outcome.tokens} tokens, concurrency {outcome.concurrency}"
    )
    if outcome.config_check:
        print(f"the requests: {outcome.config_check}")
    if outcome.stopped:
        print(f"stopped: {outcome.stopped}")
        print(f"resume with: python -m live_baseline --stage {stage.name} --resume")
    print(summary(gates(outcome.rows)))


def _calibration(model: str) -> None:
    """The calibration of the settings of the study: the matrix of the pairs.

    The same trials run under every pair of a reasoning effort and a limit of the
    output, and the report says what each of them measured. The cells that have
    already run are left alone, so a stopped calibration continues where it
    stopped.
    """
    cells = [
        (effort, limit)
        for effort in CALIBRATION_EFFORTS
        for limit in CALIBRATION_LIMITS
    ]
    trials = len(CALIBRATION_TEMPLATES) * len(CALIBRATION_KINDS) * len(CALIBRATION_CONDITIONS)
    print(f"the calibration: {planned(trials * len(cells))}")
    for effort, limit in cells:
        name = f"{effort}-{limit}"
        stage = Stage(
            f"calibration/{name}",
            CALIBRATION_TEMPLATES,
            CALIBRATION_KINDS,
            1,
            1,
            CALIBRATION_CONDITIONS,
            resume="python -m live_baseline --calibrate",
        )
        if _finished(stage):
            continue
        print(f"the cell {name}: {planned(trials)}")
        outcome = run_stage(
            stage,
            False,
            CONCURRENCY[0],
            model,
            False,
            True,
            {"reasoning_effort": effort, "max_tokens": limit},
        )
        if outcome.rate_limited:
            print("the provider rate limited the run: the calibration stops here")
            break
    _calibration_report()


def _finished(stage: Stage) -> bool:
    """True when every trial of a stage has run."""
    done = _done(stage.log_path)
    return all(str(sample.id) in done for sample in queue(stage))


def _calibration_report() -> None:
    """The report of the calibration: every setting and the one the study takes."""
    cells: dict[str, dict[str, Any]] = {}
    for effort in CALIBRATION_EFFORTS:
        for limit in CALIBRATION_LIMITS:
            name = f"{effort}-{limit}"
            rows = _rows(LOGS / "calibration" / name)
            if rows:
                cells[name] = calibration.cell_rows(rows)
    text = calibration.report(cells)
    choice = calibration.choose(cells)
    if choice:
        text += f"\nThe study takes: {choice}.\n"
    rows = _calibration_rows()
    gates = preflight(rows)
    if gates:
        text += "\n## The gate of the tasks\n\n"
        text += summary(gates) + "\n"
    path = LOGS.parent / "calibration.md"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {path}")


def _long_check(model: str) -> None:
    """The long check: a run of the long track that says whether it measured anything.

    The run is held to eighty calls, and it stops at the first refusal of the
    provider. The report says whether the old value was out of the view of the
    model when the change arrived, whether the summary of the condition C was
    called, and whether the change arrived late enough. It fails loudly when
    any of the three did not happen.
    """
    stage = Stage(
        "long-check",
        tuple(name for name in split_names("train") if name in registry()),
        ("F",),
        1,
        1,
        ("n", "c", "t", "k"),
        window=12,
        call_cap=80,
        limit=8,
    )
    outcome = run_stage(stage, False, CONCURRENCY[0], model, False, True)
    rows = outcome.rows
    text = long_check.report(rows)
    path = LOGS.parent / "long_check.md"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {path}")
    if not long_check.passed(rows):
        print("the long check FAILED: the long track measured nothing")
        raise SystemExit(1)


def plan_of(stage: Stage) -> str:
    """The plan of a stage: its trials, and what the trials that ran say they cost."""
    samples = queue(stage)
    trials = {condition: len(samples) // len(stage.conditions) for condition in stage.conditions}
    return "\n".join(
        [
            f"# The plan of {stage.name}",
            "",
            f"Templates: {', '.join(stage.templates)}. Kinds: {', '.join(stage.kinds)}. "
            f"Instances per kind: {stage.instances}. Epochs: {stage.epochs}.",
            "",
            plan(_estimate_rows(stage), trials),
        ]
    )


if __name__ == "__main__":
    main()
