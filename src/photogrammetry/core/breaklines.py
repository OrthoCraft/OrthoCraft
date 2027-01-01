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
# In feet. A line with another beside it, higher or lower, is the top or bottom of a wall or curb.
WALL = 6.0  # the widest a wall or curb is taken to be, seen from above
STEP = 0.4  # the least difference in height between its two lines
CLEAR = 2.0  # how far beside them the cloud is ignored, for a tall wall
APART = 0.25  # the least the bottom line stands off the top one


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


SHALLOW = 15.0  # degrees: lines meeting flatter than this are a wall's two, drawn together
CORNER = 0.5  # feet: a wall's two lines may cross this close to a corner of each
_last: tuple = (None, [])  # the lines last checked, and where they crossed


def crossings(project: Project) -> list:
    """(east, north, height) wherever a breakline crosses another, or itself, as seen from
    above: the surface can't follow both there. height is the higher line's, NaN if neither
    has one."""
    global _last
    used = {layer.name for layer in project.layers if layer.breakline and layer.visible}
    chosen = [f for f in project.features
              if f.layer in used and f.kind != KIND_POINT and len(f.vertices) > 1]
    key = (project.crs.unit, repr([(f.kind, f.vertices, f.segments) for f in chosen]))
    if key == _last[0]:
        return _last[1]
    tol = linework.TOLERANCE[project.crs.unit]
    corner = CORNER * (0.3048 if project.crs.unit == "m" else 1.0)
    lines = []
    for f in chosen:
        points = np.asarray(linework.tessellate(f, tol)[0], float)
        if f.kind == KIND_POLYGON and np.hypot(*(points[0, :2] - points[-1, :2])) > SAME:
            points = np.vstack([points, points[:1]])
        corners = np.array([v[:2] for v in f.vertices], float)
        lines.append((points, cKDTree(corners)))
    found: list = []
    for i, (a, a_corners) in enumerate(lines):
        for j in range(i, len(lines)):
            b, b_corners = lines[j]
            if (a[:, :2].min(0) > b[:, :2].max(0)).any() or (b[:, :2].min(0) > a[:, :2].max(0)).any():
                continue
            p, r = a[:-1, None, :], np.diff(a, axis=0)[:, None, :]
            q, s = b[None, :-1, :], np.diff(b, axis=0)[None, :, :]
            turn = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
            size = np.hypot(r[..., 0], r[..., 1]) * np.hypot(s[..., 0], s[..., 1])
            steep = np.abs(turn) > size * np.sin(np.radians(SHALLOW))
            turn = np.where(steep, turn, 1.0)
            gap = q - p
            t = (gap[..., 0] * s[..., 1] - gap[..., 1] * s[..., 0]) / turn
            u = (gap[..., 0] * r[..., 1] - gap[..., 1] * r[..., 0]) / turn
            hit = steep & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
            for m, n in zip(*np.nonzero(hit)):
                if i == j and (n <= m + 1):
                    continue  # itself, or the next piece
                at = p[m, 0] + r[m, 0] * t[m, n]
                other = q[0, n, 2] + s[0, n, 2] * u[m, n]
                # lines that only meet end to end are joined, not crossed
                ends = [min(np.hypot(*(at[:2] - line[k, :2])) for k in (0, -1)) <= SAME
                        for line in (a, b)]
                if all(ends):
                    continue
                if (i != j and abs(at[2] - other) > 0 and a_corners.query(at[:2])[0] <= corner
                        and b_corners.query(at[:2])[0] <= corner):
                    continue  # a wall's corner
                if any(np.hypot(at[0] - e, at[1] - north) <= corner for e, north, _ in found):
                    continue
                found.append((float(at[0]), float(at[1]), float(np.fmax(at[2], other))))
    _last = key, found
    return found


def _runs(points: np.ndarray, keep: np.ndarray) -> list:
    edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(np.int8), 0]))
    return [points[a:b] for a, b in zip(edges[::2], edges[1::2])]


def _nearest(points: np.ndarray, run: np.ndarray):
    """For each point, its distance in plan to the line, the foot on it, and which piece."""
    a, along = run[:-1], np.diff(run, axis=0)
    length = np.maximum((along[:, :2] ** 2).sum(1), 1e-12)
    t = np.clip(((points[:, None, :2] - a[None, :, :2]) * along[None, :, :2]).sum(2) / length, 0, 1)
    feet = a[None] + along[None] * t[..., None]
    apart = np.hypot(*np.moveaxis(points[:, None, :2] - feet[..., :2], 2, 0))
    piece = apart.argmin(1)
    at = np.arange(len(points))
    return apart[at, piece], feet[at, piece], piece


def _dense(run: np.ndarray, every: float) -> np.ndarray:
    out = [run[:1]]
    for a, b in zip(run[:-1], run[1:]):
        n = max(int(np.ceil(np.hypot(*(b - a)[:2]) / every)), 1)
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(out)


def held_apart(lines: list, height, foot: float) -> list:
    """The lines, with the bottom of each wall kept from reaching or crossing the line on top.

    A wall is nearly upright, so lines traced along its top and bottom often touch or cross
    seen from above, which no surface can follow. height(xy) is the ground's height there;
    it says which side of the top line is the low one. foot: one foot in project units.
    """
    lines = [(name, np.asarray(run, float)) for name, run in lines
             if len(run) > 1 and np.ptp(run[:, :2], axis=0).max() > SAME]
    out = []
    for i, (name, run) in enumerate(lines):
        dense = _dense(run, foot / 2)
        moved = False
        for j, (_, other) in enumerate(lines):
            if i == j:
                continue
            apart, feet, piece = _nearest(dense, other)
            under = (apart < APART * foot) & (feet[:, 2] - dense[:, 2] > STEP * foot)
            if not under.any():
                continue
            along = np.diff(other[:, :2], axis=0)
            along /= np.maximum(np.hypot(*along.T), 1e-12)[:, None]
            left = np.column_stack([-along[:, 1], along[:, 0]])  # of each piece of the top line
            middle = (other[:-1, :2] + other[1:, :2]) / 2
            weight = np.hypot(*np.diff(other[:, :2], axis=0).T)
            higher = height(middle + left * 4 * foot) - height(middle - left * 4 * foot)
            higher = np.nansum(higher * weight)
            side = -1.0 if higher > 0 else 1.0  # towards the low ground
            dense[under, :2] = feet[under, :2] + side * APART * foot * left[piece[under]]
            moved = True
        out.append((name, dense if moved else run))
    return out


def between(points: np.ndarray, runs: list, foot: float = 1.0) -> np.ndarray:
    """Which of the (n, 2) plan points are on a breakline, or have two on opposite sides
    close enough to be the top and bottom of one wall."""
    out = np.zeros(len(points), bool)
    if not len(points) or not runs:
        return out
    apart, towards = [], []
    for run in runs:
        d, at, _ = _nearest(points, run)
        apart.append(d)
        towards.append((at[:, :2] - points) / np.maximum(d, 1e-9)[:, None])
    apart, towards = np.array(apart), np.array(towards)
    out |= (apart <= 0.5 * foot).any(axis=0)
    near = apart <= WALL * foot
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            out |= near[i] & near[j] & ((towards[i] * towards[j]).sum(1) < -0.7)
    return out


def _clearance(vertices: np.ndarray, owner: np.ndarray, lines: list, foot: float):
    """How far round each vertex the cloud is ignored: 0 unless it is part of a wall."""
    reach = np.zeros(len(vertices))
    for j, run in enumerate(lines):
        apart, feet, _ = _nearest(vertices, run)
        step = np.abs(feet[:, 2] - vertices[:, 2])
        wall = (owner != j) & (apart <= WALL * foot) & (step > STEP * foot)
        reach[wall] = np.maximum(reach[wall], np.minimum(step[wall], CLEAR * foot))
    return reach


def triangulate(ground: np.ndarray, lines: list, spacing: float, inside, foot: float = 1.0,
                follow=()):
    """A TIN of the (n, 3) ground points and the lines.

    inside(xy) says which plan positions are within the surface. Returns (points, faces,
    pieces of line that the triangles couldn't follow, which is where lines cross).

    follow are smoothed contours as (height, (n, 2)): they become sides of triangles too, so
    that contours cut from this surface run along them. They are never walls, and give way to
    the lines.
    """
    origin = ground[0, :2].copy() if len(ground) else np.zeros(2)
    ground = ground - [*origin, 0]
    lines = [run - [*origin, 0] for _, run in lines]
    lines = [run for line in lines for run in _runs(line, inside(line[:, :2] + origin))
             if len(run) > 1]

    vertices: list = []
    pieces: list = []
    owner: list = []
    for number, line in enumerate(lines):
        for a, b in zip(line[:-1], line[1:]):
            n = max(int(np.ceil(np.hypot(*(b - a)[:2]) / (spacing / 2))), 1)
            at = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
            first = len(vertices)
            vertices.extend(at)
            owner.extend([number] * len(at))
            pieces.extend((first + i, first + i + 1) for i in range(n))
    if not vertices:
        vertices = np.empty((0, 3))
    vertices = np.asarray(vertices, float)
    reach = _clearance(vertices, np.asarray(owner, int), lines, foot) if len(vertices) else []
    walls = vertices[np.asarray(reach) > 0] if len(vertices) else vertices
    reach = np.asarray(reach)[np.asarray(reach) > 0] if len(vertices) else np.empty(0)
    vertices, pieces = _merge(vertices, np.asarray(pieces, np.int64).reshape(-1, 2))
    vertices, pieces = _junctions(vertices, pieces)

    if len(vertices) and len(ground):
        near, _ = cKDTree(vertices[:, :2]).query(ground[:, :2])
        keep = near > spacing / 2
        if len(walls):
            # Between and beside a wall's lines the cloud is its blurred face: go straight
            # across. A point is between them if it has wall on two opposite sides.
            tree = cKDTree(walls[:, :2])
            apart, which = tree.query(ground[:, :2], k=min(24, len(walls)),
                                      distance_upper_bound=WALL * foot)
            apart, which = apart.reshape(len(ground), -1), which.reshape(len(ground), -1)
            found = np.isfinite(apart)
            which = np.where(found, which, 0)
            keep &= ~(found & (apart <= reach[which])).any(axis=1)
            off = walls[which, :2] - ground[:, None, :2]
            off /= np.maximum(apart, 1e-9)[..., None]
            facing = np.einsum("nd,nkd->nk", off[:, 0], off) < -0.7
            keep &= ~(found[:, 0] & (facing & found).any(axis=1))
        ground = ground[keep]
    for height, xy in follow:
        xy = np.asarray(xy, float) - origin
        run = _dense(np.column_stack([xy, np.full(len(xy), height)]), spacing / 2)
        ok = inside(run[:, :2] + origin)
        if len(vertices):
            ok &= cKDTree(vertices[:, :2]).query(run[:, :2])[0] > spacing / 4
        for part in _runs(run, ok):
            if len(part) > 1:
                first = len(vertices)
                vertices = np.vstack([vertices, part])
                pieces = np.vstack([pieces, np.column_stack(
                    [np.arange(first, len(vertices) - 1), np.arange(first + 1, len(vertices))])])
    if len(follow):
        vertices, pieces = _merge(vertices, pieces)  # a closed ring ends where it began
        if len(ground):
            ground = ground[cKDTree(vertices[:, :2]).query(ground[:, :2])[0] > spacing / 2]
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
    good = inside(corners.mean(axis=1) + origin) & (longest <= 4 * spacing)
    if len(walls):  # a wall is crossed whatever the cloud saw of it
        on = np.zeros(len(points), bool)
        near, _ = cKDTree(walls[:, :2]).query(vertices[:, :2])
        on[:len(vertices)] = near <= SAME
        good |= on[faces].all(axis=1) & (longest <= 2 * WALL * foot)
    faces = faces[good]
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
