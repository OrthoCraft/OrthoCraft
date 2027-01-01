"""Which Fine Detail outlines the current dense cloud was measured with."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .area import FINE
from .project import KIND_POLYGON, Feature, Project


def outlines(project: Project) -> list[tuple[int, Feature]]:
    """(number in project.features, outline) for every Fine Detail outline."""
    return [(i, f) for i, f in enumerate(project.features)
            if f.layer == FINE and f.kind == KIND_POLYGON and len(f.vertices) >= 3]


def name_outlines(project: Project) -> None:
    """Give each outline without a name the next number. Numbers are never handed out twice."""
    seen: set[str] = set()
    for _, feature in outlines(project):
        if not feature.name or feature.name in seen:
            project.settings["fine_named"] = project.settings.get("fine_named", 0) + 1
            feature.name = f"Outline {project.settings['fine_named']}"
        seen.add(feature.name)


def key(feature: Feature) -> str:
    """Changes when the outline is edited on the ground; heights don't matter."""
    shape = [[round(e, 2), round(n, 2)] for e, n, _ in feature.vertices], [
        s if not isinstance(s, list) else [round(s[0], 2), round(s[1], 2)] for s in feature.segments]
    return hashlib.sha1(json.dumps(shape).encode()).hexdigest()[:12]


def record_path(cloud: str | Path) -> Path:
    return Path(cloud).with_name(Path(cloud).stem + "_fine.json")


def record(cloud: str | Path, project: Project, leave_out=()) -> None:
    """leave_out: keys of outlines this cloud has no fine points for."""
    record_path(cloud).write_text(json.dumps(
        [k for k in (key(f) for _, f in outlines(project)) if k not in leave_out]))


def measured(cloud: str | Path) -> set[str]:
    try:
        return set(json.loads(record_path(cloud).read_text()))
    except (OSError, ValueError):
        return set()
