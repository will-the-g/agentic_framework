"""The sealed sets: the templates no round may see and no code path may reach.

The held-out set and the reserve of the study are sealed here. They are not in
the library, the splits of the library do not name them, and the code that
generates, runs or reads a trial refuses them: only the admission battery, which
checks a task offline and never lets a model near it, may build them.

The seal is lifted by a freeze tag: a file that says which version of the study
the sets were frozen for. While the tag is missing the sets are unreachable from
every path that could run a model over them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from generator.grammar import KIND_LATE, Spec
from generator.library import TemplateDef, build_spec_from, knobs_for, shapes_of

SEALED_DIR = Path(__file__).resolve().parent / "sealed"
MANIFEST = SEALED_DIR / "manifest.json"
FREEZE = SEALED_DIR / "FREEZE"
HELD_OUT = SEALED_DIR / "held_out.yaml"
HELD_OUT_BLIND = SEALED_DIR / "held_out_blind.yaml"
RESERVE = SEALED_DIR / "reserve.yaml"


def sealed_names() -> tuple[str, ...]:
    """The names of the sealed templates."""
    if not MANIFEST.exists():
        return ()
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return tuple(str(name) for name in data.get("templates", []))


def is_sealed(name: str) -> bool:
    """True when a name is one of the sealed templates."""
    return name in set(sealed_names())


def frozen() -> bool:
    """True when the seal is lifted."""
    return FREEZE.exists()


def require_freeze(action: str) -> None:
    """Refuse to act on the sealed sets while the seal holds."""
    if frozen():
        return
    raise RuntimeError(
        f"the sealed sets may not {action}: the seal is lifted by a freeze tag, and "
        f"{FREEZE.name} does not exist"
    )


def records(path: Path = HELD_OUT) -> dict[str, Any]:
    """The records of a sealed set, as the data holds them."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("a sealed set does not hold a mapping")
    return dict(data)


def build_spec(name: str, kind: str, seed: int, path: Path = HELD_OUT) -> Spec:
    """The task of a sealed template, built offline.

    The builder is the compiler of the library, and the shapes are the ones of the
    grammar: a sealed template is a task of the same kind as every other.
    """
    knobs = knobs_for(kind, seed)
    return build_spec_from(_definition(name, path), kind, seed, knobs)


def _definition(name: str, path: Path) -> TemplateDef:
    """The record of a sealed template, as the compiler reads it."""
    from generator.library import _template

    shapes = shapes_of()
    for record in records(path).get("templates", []):
        if str(record.get("name")) == name:
            return _template(record, shapes)
    raise KeyError(f"the sealed set holds no template named {name}")


def seal(paths: tuple[Path, ...] = (HELD_OUT, HELD_OUT_BLIND, RESERVE)) -> dict[str, Any]:
    """Write the manifest of the sealed sets: the names and the hashes of the records."""
    templates: list[str] = []
    hashes: dict[str, str] = {}
    for path in paths:
        data = records(path)
        for record in data.get("templates", []):
            name = str(record.get("name"))
            templates.append(name)
            hashes[name] = hashlib.sha256(
                json.dumps(record, sort_keys=True).encode("utf-8")
            ).hexdigest()
    manifest = {"templates": templates, "hashes": hashes}
    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def battery(paths: tuple[Path, ...] = (HELD_OUT, HELD_OUT_BLIND, RESERVE)) -> list[str]:
    """The admission battery over the sealed sets, on the short and the long track.

    The battery is an offline check: it builds the task and looks at it, and no
    model ever sees it.
    """
    from generator.admission import admit_instance
    from generator.grammar import KIND_LATE

    failures: list[str] = []
    for path in paths:
        for record in records(path).get("templates", []):
            name = str(record["name"])
            read_name = str(record.get("read_tool", ""))
            place_name = str(record.get("place_tool", ""))
            for kind in ("A", "B", "C", "D", "E", KIND_LATE):
                for seed in (1, 2, 3):
                    instance = _instance(name, kind, seed, path)
                    for check in admit_instance(
                        instance,
                        lambda name=name, kind=kind, seed=seed, path=path: _instance(
                            name, kind, seed, path
                        ),
                        read_name,
                        place_name,
                    ):
                        if not check.passed:
                            failures.append(
                                f"{name} {kind} {seed}: {check.name} ({check.detail})"
                            )
    return failures


def instance(name: str, kind: str, seed: int, path: Path = HELD_OUT) -> Any:
    """The instance of a sealed task, built offline."""
    from generator.instances import _adjust, instance_of_spec

    spec = _adjust(build_spec(name, kind, seed, path), kind)
    knobs = knobs_for(kind, seed)
    return instance_of_spec(spec, knobs.depth, knobs.channel)


def _instance(name: str, kind: str, seed: int, path: Path) -> Any:
    """The instance of a sealed task, built offline."""
    return instance(name, kind, seed, path)


def freeze(tag: str) -> None:
    """Lift the seal, for the version of the study the tag names."""
    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE.write_text(tag, encoding="utf-8")


def long_track_instances(name: str, seeds: tuple[int, ...] = (1, 2)) -> list[Spec]:
    """The specs of a sealed template on the long track."""
    return [build_spec(name, KIND_LATE, seed) for seed in seeds]
