"""Lines on breakline layers, and a TIN that keeps to them.

The surface's triangles may not cross a breakline: the line is cut into short pieces, ground
points close to it are dropped, and each piece has to be a side of a triangle.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from . import linework
from .project import KIND_POINT, KIND_POLYGON, Project

SAME = 0.02  # project units: points this close in plan are one point
PASSES = 8  # most times a piece is halved to make the triangles follow it


def lines_of(project: Project) -> tuple[list, int]:
    """([(layer name, (n, 3) array)], how many lines had no elevation to use)."""
    used = {layer.name for layer in project.layers if layer.breakline}
    tol = linework.TOLERANCE[project.crs.unit]
    out, without = [], 0
    for f in project.features:
        if f.layer not in used or f.kind == KIND_POINT:
            continue
        points, _ = linework.tessellate(f, tol)
        if f.kind == KIND_POLYGON and len(points) > 2 \
                and np.hypot(*(points[0, :2] - points[-1, :2])) > SAME:
            points = np.vstack([points, points[:1]])
        known = np.isfinite(points[:, 2]) if len(points) else np.empty(0, bool)
        runs = [run for run in _runs(points, known) if len(run) > 1]
        out += [(f.layer, run) for run in runs]
        without += not known.all()
    return out, without


def _runs(points: np.ndarray, keep: np.ndarray) -> list:
    edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(np.int8), 0]))
    return [points[a:b] for a, b in zip(edges[::2], edges[1::2])]


def triangulate(ground: np.ndarray, lines: list, spacing: float, inside):
    """A TIN of the (n, 3) ground points and the lines.

    inside(xy) says which plan positions are within the surface. Returns (points, faces,
    pieces of line that the triangles couldn't follow, which is where lines cross).
    """
    origin = ground[0, :2].copy() if len(ground) else np.zeros(2)
    ground = ground - [*origin, 0]
    lines = [run - [*origin, 0] for _, run in lines]
    lines = [run for line in lines for run in _runs(line, inside(line[:, :2] + origin))
             if len(run) > 1]

    vertices: list = []
    pieces: list = []
    for line in lines:
        for a, b in zip(line[:-1], line[1:]):
            n = max(int(np.ceil(np.hypot(*(b - a)[:2]) / (spacing / 2))), 1)
            at = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
            first = len(vertices)
            vertices.extend(at)
            pieces.extend((first + i, first + i + 1) for i in range(n))
    if not vertices:
        vertices = np.empty((0, 3))
    vertices = np.asarray(vertices, float)
    vertices, pieces = _merge(vertices, np.asarray(pieces, np.int64).reshape(-1, 2))
    vertices, pieces = _junctions(vertices, pieces)

    if len(vertices) and len(ground):
        near, _ = cKDTree(vertices[:, :2]).query(ground[:, :2])
        ground = ground[near > spacing / 2]
    missed = np.empty((0, 2), np.int64)
    for attempt in range(PASSES + 1):
        points = np.vstack([vertices, ground])
        if len(points) < 3:
            return np.empty((0, 3)), np.empty((0, 3), np.int64), 0
        mesh = Delaunay(points[:, :2])
        faces = mesh.simplices.astype(np.int64)
        sides = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                                        faces[:, [2, 0]]]), axis=1)
        have = sides[:, 0] * len(points) + sides[:, 1]
        want = np.sort(pieces, axis=1)
        lost = ~np.isin(want[:, 0] * len(points) + want[:, 1], have)
        missed = pieces[lost]
        if not len(missed) or attempt == PASSES:
            break
        middle = (vertices[missed[:, 0]] + vertices[missed[:, 1]]) / 2
        new = np.arange(len(middle)) + len(vertices)
        vertices = np.vstack([vertices, middle])
        pieces = np.vstack([pieces[~lost], np.column_stack([missed[:, 0], new]),
                            np.column_stack([new, missed[:, 1]])])

    corners = points[faces][:, :, :2]
    longest = np.hypot(*np.moveaxis(corners - np.roll(corners, 1, axis=1), 2, 0)).max(axis=1)
    faces = faces[inside(corners.mean(axis=1) + origin) & (longest <= 4 * spacing)]
    used = np.unique(faces)
    return points[used] + [*origin, 0], np.searchsorted(used, faces), len(missed)


def _merge(vertices: np.ndarray, pieces: np.ndarray):
    """One vertex where lines share a place, such as where one ends on another's corner."""
    if not len(vertices):
        return vertices, pieces
    close = cKDTree(vertices[:, :2]).query_ball_point(vertices[:, :2], SAME)
    first = np.array([min(c) for c in close])
    keep = np.unique(first)
    pieces = np.searchsorted(keep, first)[pieces]
    return vertices[keep], pieces[pieces[:, 0] != pieces[:, 1]]


def _junctions(vertices: np.ndarray, pieces: np.ndarray):
    """Cut a piece in two where another line's end lies on it."""
    if not len(pieces):
        return vertices, pieces
    tree = cKDTree(vertices[:, :2])
    a, b = vertices[pieces[:, 0], :2], vertices[pieces[:, 1], :2]
    reach = np.hypot(*(b - a).T) / 2
    near = tree.query_ball_point((a + b) / 2, reach)
    out = []
    for i, found in enumerate(near):
        start, end = pieces[i]
        along = b[i] - a[i]
        length = float(np.hypot(*along))
        on = []
        for j in found:
            if j in (start, end):
                continue
            off = vertices[j, :2] - a[i]
            t = float(off @ along) / length ** 2
            if 0 < t < 1 and abs(off[0] * along[1] - off[1] * along[0]) / length <= SAME:
                on.append((t, j))
        chain = [start, *(j for _, j in sorted(on)), end]
        out += list(zip(chain[:-1], chain[1:]))
    return vertices, np.asarray(out, np.int64)
