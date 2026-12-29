"""Snapping a point being placed to the lines already drawn."""

from __future__ import annotations

import numpy as np

from photogrammetry.core import linework as geometry
from photogrammetry.core.project import KIND_POINT, KIND_POLYGON

from .state import AppState


def line_snap(state: AppState, cursor, project_points, skip: int | None = None):
    """(kind, [e, n, z or None]) of the line snap at a cursor position, or None.

    project_points turns world rows (e, n, z, nan if unknown) into screen rows
    (x, y, divisor). "start" means the first point of the line being drawn.
    """
    outline = state.tool == KIND_POLYGON  # area outlines snap only to their first corner
    if not (state.snap_lines or outline):
        return None
    tol = geometry.TOLERANCE[state.project.crs.unit]

    def pair(rows):
        world = np.array([[e, n, np.nan if z is None else z] for e, n, z in rows], float)
        return project_points(world), world

    if outline:
        if len(state.draft) < 3:
            return None
        start = pair(state.draft[:1])
        found = geometry.snap_to([(start, start)], cursor)
        return ("start", found[1]) if found else None

    lines = []
    for i, f in enumerate(state.project.features):
        if i == skip or not state.project.shown(f):
            continue
        vertices = pair(f.vertices)
        if f.kind == KIND_POINT:
            lines.append((vertices, vertices))
            continue
        path = [list(v) for v in geometry.tessellate(f, tol)[0]]
        lines.append((vertices, pair(path)))
    if len(state.draft) > 1:
        start = pair(state.draft[:1])
        found = geometry.snap_to([(start, start)], cursor)
        if found and found[0] == "end":
            return "start", found[1]
    return geometry.snap_to(lines, cursor)
