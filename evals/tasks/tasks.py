"""The Inspect tasks: one per condition, over the same instances.

Every condition sees the same instances, the same domain tools, the same events
and the same limits; only the state mechanism differs.
"""

from __future__ import annotations

import json
from typing import Any

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample

from conditions.builders import make_solver, mixed_kernel
from config.study import load_study
from generator.grammar import KINDS, fact_values, world_state
from generator.instances import TEMPLATES, Instance, generate, spec_from_dict, spec_to_dict
from scorers.grader import grader
from scorers.state_grader import state_grader

EPOCHS = 3
MESSAGE_LIMIT = 25
RUNAWAY_GUARD_TOKENS = 250000
RUNAWAY_GUARD_SECONDS = 300
SEEDS = 2


def limits() -> dict[str, int]:
    """The limits of a sample, from the settings of the study."""
    study = load_study().get("study", {})
    configured = dict(study.get("limits", {}))
    return {
        "message_limit": int(configured.get("message_limit", MESSAGE_LIMIT)),
        "runaway_guard_tokens": int(
            configured.get("runaway_guard_tokens", RUNAWAY_GUARD_TOKENS)
        ),
        "runaway_guard_seconds": int(
            configured.get("runaway_guard_seconds", RUNAWAY_GUARD_SECONDS)
        ),
    }


def instance_sample(instance: Instance, condition: str) -> Sample:
    """The sample of an instance: the question, the target and the metadata."""
    target = {
        "oracle": instance.oracle,
        "stale": instance.stale,
        "world": instance.oracle_world,
        "tolerance": instance.spec.tolerance,
    }
    metadata = {
        "template": instance.spec.template,
        "kind": instance.spec.kind,
        "channel": instance.channel,
        "depth": instance.depth,
        "condition": condition,
        "hash": instance.hash,
        "spec": spec_to_dict(instance.spec),
        "oracle": instance.oracle,
        "stale": instance.stale,
        "world": instance.oracle_world,
        "tolerance": instance.spec.tolerance,
    }
    return Sample(
        id=f"{instance.spec.template}-{instance.spec.kind}-{condition}-{instance.hash[:8]}",
        input=instance.question,
        target=json.dumps(target),
        metadata=metadata,
    )


def samples(
    condition: str,
    templates: tuple[str, ...] = TEMPLATES,
    kinds: tuple[str, ...] = KINDS,
    seeds: int = SEEDS,
) -> list[Sample]:
    """The samples of a task: one per template, kind and seed."""
    rows: list[Sample] = []
    for template in templates:
        for kind in kinds:
            for seed in range(1, seeds + 1):
                rows.append(instance_sample(generate(template, kind, seed), condition))
    return rows


def make_task(
    condition: str,
    templates: tuple[str, ...] = TEMPLATES,
    kinds: tuple[str, ...] = KINDS,
    seeds: int = SEEDS,
) -> Task:
    """The task of a condition."""
    configured = limits()
    return Task(
        name=f"state-kernel-{condition}",
        dataset=MemoryDataset(samples=samples(condition, templates, kinds, seeds)),
        solver=make_solver(condition),
        scorer=[grader(), state_grader()],
        epochs=EPOCHS,
        message_limit=configured["message_limit"],
        token_limit=configured["runaway_guard_tokens"],
        time_limit=configured["runaway_guard_seconds"],
    )


def mixed_task(samples: list[Sample], epochs: int = 1) -> Task:
    """One task over a queue of samples, each carrying the condition it runs under."""
    configured = limits()
    return Task(
        name="state-kernel-queue",
        dataset=MemoryDataset(samples=samples),
        solver=mixed_kernel(),
        scorer=[grader(), state_grader()],
        epochs=epochs,
        message_limit=configured["message_limit"],
        token_limit=configured["runaway_guard_tokens"],
        time_limit=configured["runaway_guard_seconds"],
    )


def tasks(
    conditions: tuple[str, ...] = ("n", "t", "k"),
    templates: tuple[str, ...] = TEMPLATES,
    kinds: tuple[str, ...] = KINDS,
    seeds: int = SEEDS,
) -> list[Task]:
    """The tasks of the study: one per condition."""
    return [make_task(condition, templates, kinds, seeds) for condition in conditions]


def instance_of(sample: Sample) -> Instance:
    """The instance a sample was built from, rebuilt from its metadata."""
    metadata = sample.metadata or {}
    spec = metadata.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("the sample carries no spec")
    target = json.loads(str(sample.target))
    rebuilt = spec_from_dict(spec)
    return Instance(
        spec=rebuilt,
        question=str(sample.input),
        oracle=dict(target["oracle"]),
        stale=dict(target["stale"]),
        oracle_world=dict(target["world"]),
        stale_world=world_state(rebuilt, fact_values(rebuilt)),
        hash=str(metadata["hash"]),
        depth=int(metadata["depth"]),
        channel=str(metadata["channel"]),
    )


SCRIPTED_MODELS = ("oracle", "stale", "random")


def scripted_model(name: str, samples: list[Sample]) -> Any:
    """The scripted model of a name, over the instances of the samples.

    The scripted agents answer without a provider, so a study can be run offline.
    """
    from tasks.agents import oracle_agent, random_agent, stale_agent

    instances = [instance_of(sample) for sample in samples]
    if name == "oracle":
        return oracle_agent(instances)
    if name == "stale":
        return stale_agent(instances)
    if name == "random":
        return random_agent(instances)
    return None
