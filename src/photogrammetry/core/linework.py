"""Geometry of drawn lines: straight, arc and fitted-curve pieces.

A Feature's vertices are [e, n, z] (z may be None). segments[i] describes the
piece from vertex i to the next one:

    None        straight
    "curve"     part of a smooth curve through the vertices
    [e, n, z]   an arc through this middle point

A polygon has one more piece, from the last vertex back to the first.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .project import KIND_LINE, KIND_POLYGON, Feature

# How far the straight pieces standing in for a curve may stray from it, in project units.
TOLERANCE = {"m": 0.003, "ft": 0.01, "us-ft": 0.01}
JOIN = {"m": 0.3, "ft": 1.0, "us-ft": 1.0}  # line ends this close can be joined


def piece_count(f: Feature) -> int:
    n = len(f.vertices)
    if n < 2:
        return 0
    return n if f.kind == KIND_POLYGON else n - 1


def pieces(f: Feature) -> list:
    count = piece_count(f)
    return (list(f.segments) + [None] * count)[:count]


def _array(vertices) -> np.ndarray:
    return np.array([[v[0], v[1], np.nan if v[2] is None else v[2]] for v in vertices], float)


def arc_info(a, m, b):
    """(centre, radius, start angle, sweep, fraction at m) in plan; None if straight."""
    ax, ay = a[0] - m[0], a[1] - m[1]
    bx, by = b[0] - m[0], b[1] - m[1]
    d = 2 * (ax * by - ay * bx)
    if abs(d) <= 1e-9 * max(math.hypot(ax, ay) * math.hypot(bx, by), 1e-12):
        return None
    ux = (by * (ax * ax + ay * ay) - ay * (bx * bx + by * by)) / d
    uy = (ax * (bx * bx + by * by) - bx * (ax * ax + ay * ay)) / d
    centre = np.array([m[0] + ux, m[1] + uy])
    radius = math.hypot(a[0] - centre[0], a[1] - centre[1])
    angle = lambda p: math.atan2(p[1] - centre[1], p[0] - centre[0])
    start = angle(a)
    to_end = (angle(b) - start) % (2 * math.pi)
    to_mid = (angle(m) - start) % (2 * math.pi)
    sweep = to_end if to_mid <= to_end else to_end - 2 * math.pi
    turned = to_mid if sweep > 0 else to_mid - 2 * math.pi
    return centre, radius, start, sweep, min(max(turned / sweep, 0.0), 1.0)


def _unit(v: np.ndarray) -> np.ndarray:
    """v per unit of plan length (so the z part is the slope)."""
    length = math.hypot(v[0], v[1])
    return v / length if length > 1e-12 else np.zeros(3)


def _arc_direction(a, mid, b, at_end: bool) -> np.ndarray:
    info = arc_info(a, mid, b)
    if info is None:
        return _unit(b - a)
    centre, radius, start, sweep, f = info
    angle = start + (sweep if at_end else 0.0)
    turn = 1.0 if sweep > 0 else -1.0
    za, zm, zb = a[2], np.nan if mid[2] is None else mid[2], b[2]
    part = (1 - f) if at_end else f
    rise = (zb - zm) if at_end else (zm - za)
    slope = rise / max(radius * abs(sweep) * part, 1e-9)
    return np.array([-math.sin(angle) * turn, math.cos(angle) * turn, slope])


def _directions(f: Feature) -> tuple[np.ndarray, list, list]:
    """Vertices, and the direction each piece leaves and arrives with."""
    p, kinds = _array(f.vertices), pieces(f)
    n, count = len(p), len(kinds)
    closed = f.kind == KIND_POLYGON
    ends = [(p[i], p[(i + 1) % n]) for i in range(count)]
    leave, arrive = [None] * count, [None] * count
    for i, (kind, (a, b)) in enumerate(zip(kinds, ends)):
        if kind is None:
            leave[i] = arrive[i] = _unit(b - a)
        elif kind != "curve":
            leave[i] = _arc_direction(a, kind, b, False)
            arrive[i] = _arc_direction(a, kind, b, True)
    # Where two curve pieces meet, one direction weighted by the piece lengths.
    for i, kind in enumerate(kinds):
        if kind != "curve":
            continue
        j = i - 1 if i or closed else None
        if j is not None and kinds[j] == "curve":
            a, b, c = ends[j][0], p[i], ends[i][1]
            l1, l2 = math.dist(a[:2], b[:2]), math.dist(b[:2], c[:2])
            if l1 > 1e-9 and l2 > 1e-9:
                d = ((b - a) / l1 * l2 + (c - b) / l2 * l1) / (l1 + l2)
                leave[i] = arrive[j] = d
        elif j is not None:
            leave[i] = arrive[j]  # carry on from the straight or arc, with no kink
        k = (i + 1) % count if i + 1 < count or closed else None
        if k is not None and kinds[k] != "curve":
            arrive[i] = leave[k]
    for i, kind in enumerate(kinds):
        if kind != "curve":
            continue
        a, b = ends[i]
        chord = _unit(b - a)
        if leave[i] is None:
            leave[i] = chord if arrive[i] is None else 2 * chord - arrive[i]
        if arrive[i] is None:
            arrive[i] = 2 * chord - leave[i]
    return p, leave, arrive


def _hermite(a, b, m0, m1, tol: float) -> list:
    length = math.dist(a[:2], b[:2])
    m0, m1 = m0 * length, m1 * length

    def at(t):
        t2, t3 = t * t, t * t * t
        return ((2 * t3 - 3 * t2 + 1) * a + (t3 - 2 * t2 + t) * m0
                + (-2 * t3 + 3 * t2) * b + (t3 - t2) * m1)

    def split(t0, p0, t1, p1, depth):
        chord = p1[:2] - p0[:2]
        size = math.hypot(*chord)
        worst = 0.0
        for q in (0.25, 0.5, 0.75):
            off = at(t0 + (t1 - t0) * q)[:2] - p0[:2]
            worst = max(worst, abs(chord[0] * off[1] - chord[1] * off[0]) / size
                        if size > 1e-12 else math.hypot(*off))
        if worst <= tol or depth >= 10:
            return [p1]
        mid = (t0 + t1) / 2
        pm = at(mid)
        return split(t0, p0, mid, pm, depth + 1) + split(mid, pm, t1, p1, depth + 1)

    out, last = [], a
    for i in range(1, 5):
        p = at(i / 4)
        out += split((i - 1) / 4, last, i / 4, p, 0)
        last = p
    return out


def _arc_points(a, mid, b, tol: float) -> list:
    info = arc_info(a, mid, b)
    if info is None:
        return [b]
    centre, radius, start, sweep, f = info
    step = 2 * math.acos(max(1 - tol / radius, -1.0))
    count = max(2, math.ceil(abs(sweep) / max(step, 1e-6)))
    zm = np.nan if mid[2] is None else mid[2]
    out = []
    for i in range(1, count + 1):
        t = i / count
        angle = start + sweep * t
        if t <= f:
            z = a[2] + (zm - a[2]) * (t / f if f else 0)
        else:
            z = zm + (b[2] - zm) * ((t - f) / (1 - f))
        out.append(np.array([centre[0] + radius * math.cos(angle),
                             centre[1] + radius * math.sin(angle), z]))
    out[-1] = b
    return out


def tessellate(f: Feature, tol: float) -> tuple[np.ndarray, list[int]]:
    """The line as straight pieces (n by 3, nan where there is no elevation),
    and where each piece's end falls in it: [index of vertex 0, vertex 1, ...]."""
    p, leave, arrive = _directions(f)
    if not len(p):
        return np.zeros((0, 3)), []
    out, marks = [p[0]], [0]
    for i, kind in enumerate(pieces(f)):
        a, b = p[i], p[(i + 1) % len(p)]
        if kind is None:
            out.append(b)
        elif kind == "curve":
            out += _hermite(a, b, leave[i], arrive[i], tol)
        else:
            out += _arc_points(a, kind, b, tol)
        marks.append(len(out) - 1)
    return np.array(out), marks


def length(f: Feature, tol: float) -> float:
    pts, _ = tessellate(f, tol)
    return float(np.hypot(*np.diff(pts[:, :2], axis=0).T).sum()) if len(pts) > 1 else 0.0


def midpoint(f: Feature, i: int, tol: float) -> list:
    """The spot half way along piece i."""
    pts, marks = tessellate(f, tol)
    part = pts[marks[i]:marks[i + 1] + 1]
    steps = np.hypot(*np.diff(part[:, :2], axis=0).T)
    along = np.concatenate([[0], np.cumsum(steps)])
    half = along[-1] / 2
    return [None if np.isnan(v) else float(v)
            for v in (np.interp(half, along, part[:, c]) for c in range(3))]


# Where an elevation came from. "" is for lines from before it was recorded.
TYPED = "typed"
SOURCES = {"cloud": "Dense cloud", "surface": "Surface model", "sparse": "Sparse cloud",
           "line": "Another line", "edge": "Traced edge", "between": "Between its neighbours", "offset": "Offset line",
           TYPED: "Typed", "": "Not recorded"}


# Editing. Each returns or changes Features; vertices stay plain lists. ---------

def source_of(f: Feature, k: int) -> str:
    """Where vertex k's elevation came from: a key of SOURCES, "" if it wasn't recorded."""
    if k in f.typed:
        return TYPED
    return f.sources[k] if k < len(f.sources) else ""


def sources(f: Feature) -> list[str]:
    return [source_of(f, k) for k in range(len(f.vertices))]


def set_vertex(f: Feature, k: int, vertex: list, source: str) -> None:
    """Put vertex k somewhere, saying where its elevation came from."""
    known = sources(f)
    known[k] = source
    f.vertices[k] = vertex
    _record(f, known)


def _record(f: Feature, known: list) -> None:
    f.sources = list(known) if any(known) else []
    f.typed = [i for i, source in enumerate(known) if source == TYPED]


def source_summary(f: Feature) -> str:
    """Such as "dense cloud 12, typed 1"."""
    known = [s for s, v in zip(sources(f), f.vertices) if v[2] is not None]
    parts = [f"{title.lower()} {known.count(key)}" for key, title in SOURCES.items() if key in known]
    missing = len(f.vertices) - len(known)
    return ", ".join(parts + ([f"no height {missing}"] if missing else []))


def _set(f: Feature, vertices: list, kinds: list, known: list) -> None:
    f.vertices = vertices
    f.segments = kinds if any(k is not None for k in kinds) else []
    _record(f, known)


def add_point(f: Feature, i: int, vertex: list, source: str = "") -> int:
    """A new vertex on piece i. Returns its index."""
    kinds, vertices, known = pieces(f), list(f.vertices), sources(f)
    old = kinds[i]
    first = second = old
    if old is not None and old != "curve":
        a, b = vertices[i], vertices[(i + 1) % len(vertices)]
        info = arc_info(a, old, b)
        first = second = None
        if info:
            centre, radius, *_ = info
            out = np.array(vertex[:2]) - centre
            vertex = [*(centre + out * radius / max(np.linalg.norm(out), 1e-12)).tolist(), vertex[2]]
            halves = []
            for x, y in ((a, vertex), (vertex, b)):
                chord_mid = (np.array(x[:2]) + np.array(y[:2])) / 2 - centre
                on = centre + chord_mid * radius / max(np.linalg.norm(chord_mid), 1e-12)
                z = None if x[2] is None or y[2] is None else (x[2] + y[2]) / 2
                halves.append([float(on[0]), float(on[1]), z])
            first, second = halves
    kinds[i:i + 1] = [first, second]
    vertices.insert(i + 1, vertex)
    known.insert(i + 1, source)
    _set(f, vertices, kinds, known)
    return i + 1


def delete_point(f: Feature, k: int) -> bool:
    """False if too few points would be left (delete the whole line instead)."""
    closed = f.kind == KIND_POLYGON
    if len(f.vertices) <= (3 if closed else 2):
        return False
    kinds, vertices = pieces(f), list(f.vertices)
    known = sources(f)
    del known[k]
    before = kinds[k - 1] if k or closed else None
    after = kinds[k] if k < len(kinds) else None
    merged = "curve" if "curve" in (before, after) else None
    del vertices[k]
    if closed:
        if k:
            kinds[k - 1:k + 1] = [merged]
        else:
            kinds = kinds[1:-1] + [merged]
    elif k == 0:
        del kinds[0]
    elif k == len(vertices):
        del kinds[-1]
    else:
        kinds[k - 1:k + 1] = [merged]
    _set(f, vertices, kinds, known)
    return True


def break_at(f: Feature, k: int) -> list[Feature]:
    """Cut at vertex k. A closed line opens there; an end vertex cuts nothing."""
    kinds, n, known = pieces(f), len(f.vertices), sources(f)
    if f.kind == KIND_POLYGON:
        order = [(k + i) % n for i in range(n)] + [k]
        opened = Feature(f.layer, KIND_LINE, [list(f.vertices[i]) for i in order])
        _set(opened, opened.vertices, kinds[k:] + kinds[:k],
             [known[i] for i in order])
        return [opened]
    if not 0 < k < n - 1:
        return [f]
    a = Feature(f.layer, f.kind, [])
    b = Feature(f.layer, f.kind, [])
    _set(a, [list(v) for v in f.vertices[:k + 1]], kinds[:k], known[:k + 1])
    _set(b, [list(v) for v in f.vertices[k:]], kinds[k:], known[k:])
    return [a, b]


def reverse(f: Feature) -> Feature:
    out = Feature(f.layer, f.kind, [])
    _set(out, [list(v) for v in f.vertices[::-1]], pieces(f)[::-1], sources(f)[::-1])
    return out


def join(a: Feature, b: Feature, reach: float) -> Feature | None:
    """One line from two whose ends are within reach, or None."""
    if KIND_LINE != a.kind or KIND_LINE != b.kind:
        return None
    options = []
    for x in (a, reverse(a)):
        for y in (b, reverse(b)):
            options.append((math.dist(x.vertices[-1][:2], y.vertices[0][:2]), len(options), x, y))
    gap, _, x, y = min(options)
    if gap > reach:
        return None
    out = Feature(a.layer, KIND_LINE, [])
    _set(out, [list(v) for v in x.vertices] + [list(v) for v in y.vertices[1:]],
         pieces(x) + pieces(y), sources(x) + sources(y)[1:])
    return out


def offset(f: Feature, distance: float, height: float, left: bool, tol: float) -> Feature:
    """A copy moved sideways in plan by distance and up by height.

    Left and right are as seen walking the line from its first point.
    """
    if len(f.vertices) < 2:
        raise ValueError("Offset needs a line.")
    source = copy.deepcopy(f)
    if "curve" in pieces(f) and abs(distance) > 5 * tol:
        # A curve through moved points drifts from a true offset, so move its fine pieces.
        pts, marks = tessellate(f, tol / 2)
        vertices, kinds = [list(f.vertices[0])], []
        for i, kind in enumerate(pieces(f)):
            if kind == "curve":
                part = pts[marks[i] + 1:marks[i + 1] + 1]
                vertices += [[float(e), float(n), None if np.isnan(z) else float(z)]
                             for e, n, z in part]
                kinds += [None] * len(part)
            else:
                vertices.append(list(f.vertices[(i + 1) % len(f.vertices)]))
                kinds.append(kind)
        if f.kind == KIND_POLYGON:
            vertices.pop()
        _set(source, vertices, kinds, [""] * len(vertices))
    p, leave, arrive = _directions(source)
    kinds, closed = pieces(source), f.kind == KIND_POLYGON
    sign = 1.0 if left else -1.0

    def normal(t):
        size = math.hypot(t[0], t[1])
        return np.array([-t[1], t[0]]) / max(size, 1e-12)

    moved = []
    for i, v in enumerate(source.vertices):
        sides = []
        if i or closed:
            sides.append(normal(arrive[i - 1]))
        if i < len(kinds):
            sides.append(normal(leave[i]))
        if len(sides) == 2:
            lean = max(1 + float(sides[0] @ sides[1]), 0.2)  # limits spikes at sharp corners
            shift = (sides[0] + sides[1]) / lean
        else:
            shift = sides[0]
        e, n = np.array(v[:2]) + sign * distance * shift
        moved.append([float(e), float(n), None if v[2] is None else v[2] + height])
    bent = []
    for i, kind in enumerate(kinds):
        if kind is None or kind == "curve":
            bent.append(kind)
            continue
        info = arc_info(source.vertices[i], kind, source.vertices[(i + 1) % len(source.vertices)])
        if info is None:
            bent.append(None)
            continue
        centre, radius, _, sweep, _ = info
        new = radius - sign * distance * (1 if sweep > 0 else -1)
        if new <= 0:
            raise ValueError("The offset is larger than an arc's radius on that side.")
        at = centre + (np.array(kind[:2]) - centre) * new / radius
        bent.append([float(at[0]), float(at[1]), None if kind[2] is None else kind[2] + height])
    out = Feature(f.layer, f.kind, [])
    _set(out, moved, bent, ["offset" if v[2] is not None else "" for v in moved])
    return out


def bulges(f: Feature, tol: float) -> list[tuple[float, float, float]]:
    """(e, n, bulge) for a flat polyline: arcs stay true arcs, curves become pieces."""
    pts, marks = tessellate(f, tol)
    out = []
    for i, kind in enumerate(pieces(f)):
        a = f.vertices[i]
        if kind is None:
            out.append((a[0], a[1], 0.0))
        elif kind == "curve":
            out += [(float(e), float(n), 0.0) for e, n, _ in pts[marks[i]:marks[i + 1]]]
        else:
            info = arc_info(a, kind, f.vertices[(i + 1) % len(f.vertices)])
            out.append((a[0], a[1], math.tan(info[3] / 4) if info else 0.0))
    if f.kind != KIND_POLYGON and f.vertices:
        out.append((f.vertices[-1][0], f.vertices[-1][1], 0.0))
    return out


SNAP_END, SNAP_NEAR = 14, 10  # reach on screen, in pixels


def spot_label(z: float, unit: str) -> str:
    """A spot elevation as written beside it: to one decimal, 12.3' in feet."""
    return f"{z:.1f}" + (" m" if unit == "m" else "'")


def snap_to(lines, cursor):
    """The end point or corner of a line near the cursor, else the nearest spot on one.

    lines holds (vertices, path) for each line, each a pair of (screen, world): screen is
    n by 3, x, y and the divisor the projection used (1 in plan), and world is n by 3
    with nan for an unknown height. Returns ("end" or "near", [e, n, z or None]) or None.
    """
    cursor = np.asarray(cursor, float)

    def out(kind, world):
        e, n, z = (float(v) for v in world)
        return kind, [e, n, None if np.isnan(z) else z]

    best, found = float(SNAP_END), None
    for (screen, world), _ in lines:
        apart = np.hypot(*(screen[:, :2] - cursor).T)
        k = int(apart.argmin())
        if apart[k] <= best:
            best, found = float(apart[k]), world[k]
    if found is not None:
        return out("end", found)
    best = float(SNAP_NEAR)
    for _, (screen, world) in lines:
        if len(screen) < 2:
            continue
        a, b = screen[:-1, :2], screen[1:, :2]
        ab = b - a
        t = np.clip(((cursor - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        apart = np.hypot(*(a + ab * t[:, None] - cursor).T)
        k = int(apart.argmin())
        if apart[k] <= best:
            best = float(apart[k])
            # Half way on screen is not half way along the line in a perspective view.
            near, far = t[k] / screen[k + 1, 2], (1 - t[k]) / screen[k, 2]
            s = near / (near + far)
            found = world[k] + (world[k + 1] - world[k]) * s
    return None if found is None else out("near", found)


def marker(kind: str, size: float = 7.0) -> list:
    """Outlines of the snap marker, as lists of (x, y) offsets in pixels, y down."""
    s = size
    if kind == "end":
        return [[(-s, -s), (s, -s), (s, s), (-s, s), (-s, -s)]]
    if kind == "near":
        return [[(-s, -s), (s, -s), (-s, s), (s, s), (-s, -s)]]
    ring = [(s * math.cos(a), s * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)]
    d = s * 0.7
    return [ring, [(-d, -d), (d, d)], [(-d, d), (d, -d)]]


SNAP_NAMES = {"end": "End Point", "near": "Nearest", "cloud": "Cloud Point"}
