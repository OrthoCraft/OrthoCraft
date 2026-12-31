"""What has changed since the calibration was made, and what that makes out of date."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .preview import ORTHO_STALE, calibration_key
from .project import ROLE_CONTROL, USE_BOTH, GroundPoint, Project

SPARSE_STALE = "sparse_not_current"
DENSE_STALE = "dense_not_current"
REOPTIMIZED = "reoptimize_seconds"


def _use(at: list) -> str:
    return at[6] if len(at) > 6 else USE_BOTH


def snapshot(project: Project) -> dict:
    """The points and marks a calibration is about to use."""
    return {p.name: {"at": [p.role, p.e, p.n, p.z, p.acc_h, p.acc_v,
                            *([p.use] if p.use != USE_BOTH else [])],
                     "marks": {Path(k).name: list(v) for k, v in p.marks.items()},
                     "auto": sorted(Path(k).name for k in p.auto)} for p in project.points}


def rename_point(project: Project, point, name: str) -> None:
    """Rename a point, along with what the calibration keeps under its name."""
    for kept in (project.results.points, project.results.used):
        if kept and point.name in kept:
            kept[name] = kept.pop(point.name)
    point.name = name


def changed_points(project: Project) -> list[tuple[str, int, int]]:
    """(point, marks of mine changed, auto marks changed) for every changed point."""
    used = project.results.used
    if not used:
        return []  # calibrated before this was recorded
    now = snapshot(project)
    out = []
    for name in list(now) + [n for n in used if n not in now]:
        empty = {"at": None, "marks": {}, "auto": []}
        a, b = used.get(name, empty), now.get(name, empty)
        mine = auto = 0
        for photo in set(a["marks"]) | set(b["marks"]):
            old, new = a["marks"].get(photo), b["marks"].get(photo)
            was_auto, is_auto = photo in a["auto"], photo in b["auto"]
            if old == new and was_auto == is_auto:
                continue
            if is_auto if new is not None else was_auto:
                auto += 1
            else:
                mine += 1
        if mine or auto or a["at"] != b["at"]:
            out.append((name, mine, auto))
    return out


def as_calibrated(project: Project) -> Project:
    """The project with each point as the calibration used it, which is what its results
    describe: the role it had then, and for control also the coordinates and accuracies.
    Points deleted since are put back. Calibrations from before this was recorded are
    left as they are. Safe to apply twice."""
    used = project.results.used
    if not used:
        return project
    points = []
    for p in project.points:
        at = used.get(p.name, {}).get("at")
        if at is None:  # added since
            points.append(p)
        elif at[0] == ROLE_CONTROL:
            points.append(replace(p, role=at[0], e=at[1], n=at[2], z=at[3], acc_h=at[4],
                                  acc_v=at[5], use=_use(at)))
        else:  # a check point was never fitted to, so a corrected survey value counts
            points.append(replace(p, role=at[0], use=_use(at)))
    here = {p.name for p in project.points}
    for name, was in used.items():
        if name not in here and name in project.results.points and was.get("at"):
            role, e, n, z, acc_h, acc_v = was["at"][:6]
            points.append(GroundPoint(name, e, n, z, role, acc_h, acc_v, use=_use(was["at"])))
    return replace(project, points=points)


def _made_from(sparse: str, project: Project) -> bool:
    """Whether the sparse cloud was built with the current cameras."""
    try:
        with np.load(sparse) as data:
            return str(data["key"]) == calibration_key(project.results)
    except (OSError, ValueError, KeyError):
        return False


def calibration_replaced(project: Project, reoptimized: float | None = None) -> None:
    """The cameras are new: what was made from the old ones is out of date."""
    ortho = project.products.orthomosaic
    if ortho and Path(ortho).exists():
        project.settings[ORTHO_STALE] = True
    dense = project.products.dense
    if dense and Path(dense).exists():
        project.settings[DENSE_STALE] = True
    sparse = project.products.sparse
    if sparse and Path(sparse).exists():
        if _made_from(sparse, project):  # calibration makes a new one itself
            project.settings.pop(SPARSE_STALE, None)
        else:
            project.settings[SPARSE_STALE] = True
    if reoptimized is None:
        project.settings.pop(REOPTIMIZED, None)
    else:
        project.settings[REOPTIMIZED] = reoptimized
