"""Following curbs and walls through the dense cloud as the cursor moves along them.

A Tracer is given where one or several lines start. As the cursor moves on, a thin slice is cut
across the edge every half foot, the steps in it are found, and each line carries on along its
own corner of them. Where there is no step to follow, the lines go straight to the cursor. The
points found are drawn as few straight pieces and arcs as stay close to them.

Lengths here are in feet, whatever the project uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import classes, model3d, pointlod
from .project import UNITS

FOOT = 0.3048
BIN = 0.1  # across a slice
CELL, BLOCK = 2.0, 40.0  # the points are looked up in cells, fetched a block at a time
STEP = 0.5  # along the line, between slices
CLICK_REACH = 0.6  # how far a click may be from the corner it means
TOLERANCE, RISE = 0.1, 0.08  # how far the drawn line may leave the found points, plan and height


class Cloud:
    """The dense cloud, read a block at a time around where it is asked about."""

    def __init__(self, xyz, tiles, origin, unit: str, bad=None):
        self.xyz, self.tiles = xyz, tiles
        self.bad = bad  # which points (in tile order) are noise, or None
        self.origin = np.asarray(origin, float)
        self.to_feet = UNITS[unit] / FOOT
        self.low = np.asarray(tiles.low, float) * self.to_feet
        self.high = np.asarray(tiles.high, float) * self.to_feet
        self._blocks: dict = {}

    def local(self, e: float, n: float) -> np.ndarray:
        """A project position as the feet used here."""
        return (np.array([e, n]) - self.origin[:2]) * self.to_feet

    def project(self, points: np.ndarray) -> np.ndarray:
        """(n, 3) here back to project east, north and height."""
        return points / self.to_feet + self.origin

    def _block(self, column: int, row: int):
        found = self._blocks.get((column, row))
        if found is None:
            x, y = column * BLOCK, row * BLOCK
            hit = np.flatnonzero((self.high[:, 0] >= x) & (self.low[:, 0] < x + BLOCK)
                                 & (self.high[:, 1] >= y) & (self.low[:, 1] < y + BLOCK))
            parts = [np.empty((0, 3), np.float32)]
            for i in hit:
                first, last = int(self.tiles.start[i]), int(self.tiles.start[i + 1])
                p = self.xyz[first:last]
                if self.bad is not None:
                    p = p[~self.bad[first:last]]
                p = np.asarray(p, np.float32) * np.float32(self.to_feet)
                parts.append(p[(p[:, 0] >= x) & (p[:, 0] < x + BLOCK)
                               & (p[:, 1] >= y) & (p[:, 1] < y + BLOCK)])
            points = np.concatenate(parts)
            side = int(BLOCK / CELL)
            key = (((points[:, 1] - y) / CELL).astype(np.int64).clip(0, side - 1) * side
                   + ((points[:, 0] - x) / CELL).astype(np.int64).clip(0, side - 1))
            order = np.argsort(key, kind="stable")
            found = self._blocks[column, row] = (points[order], key[order])
        return found

    def height(self, c, reach: float = 0.25) -> float | None:
        """The height of the points at c, or None where there are none."""
        q = self.near(c, reach)
        z = q[np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) <= reach, 2]
        return float(np.median(z)) if len(z) else None

    def near(self, c, reach: float) -> np.ndarray:
        """The points in the cells within reach of c."""
        side = int(BLOCK / CELL)
        first = np.floor((np.asarray(c) - reach) / CELL).astype(int)
        last = np.floor((np.asarray(c) + reach) / CELL).astype(int)
        out = [np.empty((0, 3), np.float32)]
        for row in range(first[1] // side, last[1] // side + 1):
            for column in range(first[0] // side, last[0] // side + 1):
                points, key = self._block(column, row)
                a, b = max(first[0] - column * side, 0), min(last[0] - column * side, side - 1)
                for r in range(max(first[1] - row * side, 0), min(last[1] - row * side, side - 1) + 1):
                    i, j = np.searchsorted(key, [r * side + a, r * side + b + 1])
                    out.append(points[i:j])
        return np.concatenate(out)


def kept_cloud(path: str | Path, unit: str) -> Cloud | None:
    """The 3D view's prepared copy of the cloud, ready at once; None if there is none."""
    path = Path(path)
    kept = model3d.view_file(path)
    if kept is None or not kept.exists():
        return None
    mapped = model3d.map_view(kept, model3d._view_stamp(path))
    if mapped is None:
        return None
    xyz, tiles, origin, order = mapped
    marked = classes.noise(path, len(xyz))
    if marked is not None:
        if order is None:
            return None
        marked = pointlod.take(marked, order, tiles)
    return Cloud(xyz, tiles, origin, unit, marked)


def open_cloud(path: str | Path, unit: str, progress=lambda fraction, message: None) -> Cloud:
    """The cloud ready to trace on. Uses the 3D view's prepared copy when there is one."""
    ready = kept_cloud(path, unit)
    if ready is not None:
        return ready
    model = model3d.load(Path(path), progress)
    if model.tiles is None:
        raise ValueError("Edges can only be followed on a point cloud.")
    return from_model(model, unit)


def from_model(model, unit: str) -> Cloud:
    """The cloud the 3D view holds, without its noise."""
    bad = None if model.cls is None else model.cls == classes.NOISE
    return Cloud(np.asarray(model.data.points), model.tiles, model.origin, unit, bad)


def profile(cloud: Cloud, c, d, width: float, half: float, ceiling=None):
    """Median height in bins across a slice at c, square to the heading d."""
    n = np.array([-d[1], d[0]])
    q = cloud.near(c, width + 1)
    r = q[:, :2] - c
    a, u = r @ d, r @ n
    keep = (np.abs(a) < half) & (np.abs(u) < width)
    if ceiling is not None:
        keep &= q[:, 2] < ceiling  # wires and branches overhead
    u, z = u[keep], q[keep, 2]
    size = int(2 * width / BIN) + 1
    out = np.full(size, np.nan)
    if len(u):
        bins = ((u + width) / BIN).astype(int)
        order = np.lexsort((z, bins))
        bins, z = bins[order], z[order]
        found, first, count = np.unique(bins, return_index=True, return_counts=True)
        enough = count >= 3
        middle = (z[first + (count - 1) // 2] + z[first + count // 2]) / 2
        out[found[enough]] = middle[enough]
    return (np.arange(size) + 0.5) * BIN - width, out


def find(u, z, sign: int, expect: float, reach: float = 1.5, height: float | None = None):
    """The step in a slice. sign: +1 when the high side is at +u. None if there is none."""
    known = np.isfinite(z)
    if known.sum() < 6:
        return None

    def level(a, b):
        keep = (u >= a) & (u <= b) & known
        return np.median(z[keep]) if keep.sum() >= 3 else np.nan

    best = None
    for t in np.arange(-reach, reach + 1e-9, BIN):
        high = level(*sorted((t + sign * 0.15, t + sign * 0.7)))
        low = level(*sorted((t - sign * 0.7, t - sign * 0.15)))
        rise = high - low
        if not np.isfinite(rise) or rise < expect:
            continue
        middle = np.interp(t, u[known], z[known])
        score = rise - abs(middle - (high + low) / 2) - 0.15 * abs(t)
        if height:
            score -= 0.3 * abs(rise - height)
        if best is None or score > best[0]:
            best = (score, t)
    if best is None:
        return None
    t = best[1]
    uu, zz = u[known], z[known]
    if sign < 0:
        uu, zz, t = -uu[::-1], zz[::-1], -t

    def surface(a, b):  # a straight fit to one side, ignoring what stands off it
        keep = (uu >= a) & (uu <= b)
        x, y = uu[keep], zz[keep]
        near = np.abs(y - np.median(y)) < 0.25
        if near.sum() < 3:
            return np.array([0.0, np.median(y)])
        fit = np.polyfit(x[near], y[near], 1)
        return fit if abs(fit[0]) < 0.25 else np.array([0.0, np.median(y[near])])

    top_fit, low_fit = surface(t + 0.15, t + 0.75), surface(t - 0.9, t - 0.2)
    fine = np.arange(t - 1.0, t + 1.0, 0.02)
    shape = np.interp(fine, uu, zz)
    middle = (np.polyval(top_fit, t) + np.polyval(low_fit, t)) / 2
    cross = np.flatnonzero((shape[:-1] < middle) & (shape[1:] >= middle))
    if not len(cross):
        return None
    face = cross[np.argmin(np.abs(fine[cross] - t))]
    i = j = face
    while i < len(fine) - 1 and shape[i] < np.polyval(top_fit, fine[i]) - 0.08:
        i += 1
    while j > 0 and shape[j] > np.polyval(low_fit, fine[j]) + 0.08:
        j -= 1
    top, toe = float(fine[i]), float(fine[j])
    ztop, ztoe = float(np.polyval(top_fit, top)), float(np.polyval(low_fit, toe))
    return {"top": sign * top, "toe": sign * toe, "ztop": ztop, "ztoe": ztoe,
            "height": ztop - ztoe}


def _heading(points: np.ndarray) -> np.ndarray:
    v = np.linalg.svd(points - points.mean(0))[2][0]
    return v if v @ (points[-1] - points[0]) > 0 else -v


# Straights and arcs ------------------------------------------------------------

def smooth(points: np.ndarray, window: int = 3) -> np.ndarray:
    """Each point averaged with its neighbours on both sides; the ends stay where they are."""
    n = len(points)
    total = np.vstack([np.zeros(points.shape[1]), np.cumsum(points, axis=0)])
    at = np.arange(n)
    half = np.minimum(window, np.minimum(at, n - 1 - at))
    return (total[at + half + 1] - total[at - half]) / (2 * half + 1)[:, None]


def _line(part: np.ndarray):
    """(plan error, height error) of a straight piece between the part's two ends."""
    a, b = part[0], part[-1]
    d = b[:2] - a[:2]
    length = np.hypot(*d)
    if length < 1e-6:
        return np.inf, np.inf
    r = part[:, :2] - a[:2]
    off = np.abs(r[:, 0] * d[1] - r[:, 1] * d[0]) / length
    t = np.clip(r @ d / length ** 2, 0, 1)
    return off.max(), np.abs(part[:, 2] - (a[2] + (b[2] - a[2]) * t)).max()


def _arc(part: np.ndarray):
    """(plan error, height error, middle point) of the best arc through the part's two ends."""
    a, b = part[0, :2], part[-1, :2]
    chord = b - a
    h = np.hypot(*chord) / 2
    if h < 1e-6 or len(part) < 5:
        return None
    m = (a + b) / 2
    n = np.array([-chord[1], chord[0]]) / (2 * h)
    r = part[1:-1, :2] - m
    across = r @ n
    want = (r * r).sum(1) - h * h
    if not (across * across).sum() > 1e-9:
        return None
    t = float((across * want).sum() / (2 * (across * across).sum()))  # centre = m + t n
    centre = m + n * t
    radius = float(np.hypot(h, t))
    if not 2 <= radius <= 1000:
        return None
    off = np.abs(np.hypot(*(part[:, :2] - centre).T) - radius).max()
    angle = np.unwrap(np.arctan2(part[:, 1] - centre[1], part[:, 0] - centre[0]))
    sweep = angle[-1] - angle[0]
    if not np.radians(8) < abs(sweep) < np.radians(300):
        return None
    share = np.clip((angle - angle[0]) / sweep, 0, 1)
    k = int(np.argmin(np.abs(share - 0.5)))
    z = np.interp(share, [0.0, share[k], 1.0], [part[0, 2], part[k, 2], part[-1, 2]])
    middle = angle[0] + sweep * share[k]
    return (off, np.abs(part[:, 2] - z).max(),
            np.array([centre[0] + radius * np.cos(middle), centre[1] + radius * np.sin(middle),
                      part[k, 2]]))


def pieces(points: np.ndarray, tolerance: float = TOLERANCE, rise_most: float = RISE) -> list:
    """[(first, last, middle or None)]: the fewest straights and arcs that stay close.

    first and last index points; middle is a point an arc goes through.
    """
    n = len(points)
    places = list(range(0, n - 1, 2)) + [n - 1]
    best = [0.0] + [np.inf] * (len(places) - 1)
    back: list = [None] * len(places)
    for i in range(len(places) - 1):
        if not np.isfinite(best[i]):
            continue
        hopeless = 0
        for j in range(i + 1, min(i + 241, len(places))):
            part = points[places[i]:places[j] + 1]
            options = []
            off, rise = _line(part)
            if (off <= tolerance and rise <= rise_most) or j == i + 1:
                options.append((1.0 + 0.2 * min(off / tolerance, 1), None))
            arc = _arc(part)
            if arc and arc[0] <= tolerance and arc[1] <= rise_most:
                options.append((1.15 + 0.2 * arc[0] / tolerance, arc[2]))
            for cost, middle in options:
                if best[i] + cost < best[j]:
                    best[j], back[j] = best[i] + cost, (i, middle)
            far = min(off, arc[0] if arc else np.inf) > 4 * tolerance or rise > 6 * rise_most
            hopeless = hopeless + 1 if far else 0
            if hopeless >= 6:
                break
    out, j = [], len(places) - 1
    while j:
        i, middle = back[j]
        out.append((places[i], places[j], middle))
        j = i
    return out[::-1]


def _on(centre, radius, angle, z):
    return np.array([centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle), z])


def cut(points: np.ndarray, fitted: list, k: int) -> tuple[list, list]:
    """(vertices, segments) of the fitted pieces from the first point up to point k."""
    if k < 1 or not fitted:
        return [], []
    from . import linework

    vertices, segments = [points[0]], []
    for i, j, middle in fitted:
        if k >= j:
            vertices.append(points[j])
            segments.append(middle)
            continue
        if k > i:  # part of this piece
            end = points[k]
            if middle is not None:
                centre, radius, start, sweep, _ = linework.arc_info(points[i], middle, points[j])
                turned = (np.arctan2(*(end[:2] - centre)[::-1]) - start) % (2 * np.pi)
                if sweep < 0:
                    turned -= 2 * np.pi
                share = np.clip(turned / sweep, 0, 1)
                end = _on(centre, radius, start + sweep * share, end[2])
                middle = _on(centre, radius, start + sweep * share / 2, points[(i + k) // 2, 2])
            else:
                a, b = points[i, :2], points[j, :2]
                t = np.clip((end[:2] - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
                end = np.array([*(a + (b - a) * t), end[2]])
            vertices.append(end)
            segments.append(middle)
        break
    return vertices, segments


# Following --------------------------------------------------------------------

@dataclass
class _Line:
    sign: int = 0  # which way the high side of its step is; 0 when it has no step
    part: str = ""  # "top" or "toe" of that step
    height: float = 0.0  # of the step, where the line starts


@dataclass
class _Station:
    at: np.ndarray  # where each line is: (lines, 3)
    c: np.ndarray  # where the slice was cut, on the top of the step that leads
    d: np.ndarray  # heading
    u: np.ndarray  # how far left of c each line is
    height: float  # of the leading step
    top: float  # the level of its top


def _turn(d, degrees: float) -> np.ndarray:
    t = np.radians(degrees)
    return np.array([d[0] * np.cos(t) - d[1] * np.sin(t), d[0] * np.sin(t) + d[1] * np.cos(t)])


def _left(d) -> np.ndarray:
    return np.array([-d[1], d[0]])


class Tracer:
    """One line, or several side by side, following the cursor from their starts.

    Click the start (several starts, then `enter`), `move` along, `click` to set a vertex,
    `enter` to end. `undo` takes back the last click. Positions in and out are project
    coordinates.
    """

    def __init__(self, cloud: Cloud, multi: bool = False):
        self.cloud, self.multi = cloud, multi
        self.reset()

    def reset(self) -> None:
        self.starts: list = []  # (x, y, z) clicked
        self.confirmed = False  # no more starts to come
        self.done: list = []  # sections already set: [(vertices, segments) for each line]
        self._undo: list = []
        self._begin()

    def _begin(self) -> None:
        self.lines: list[_Line] = []
        self.lead: int | None = None  # the line whose step the others are carried by
        self.run: list[_Station] = []  # from the last vertex set, onwards
        self._forget_run()
        self.tail: np.ndarray | None = None  # straight on to the cursor, past the run

    def _forget_run(self) -> None:
        self.at = 0  # the station the cursor is at
        self.lost, self._missed = False, 0
        self._fits: dict = {}

    @property
    def active(self) -> bool:
        return bool(self.starts)

    def _local(self, e: float, n: float) -> np.ndarray:
        return self.cloud.local(e, n)

    # Clicks ------------------------------------------------------------

    def click(self, e: float, n: float, z: float | None = None) -> bool:
        """A start, or once moving, a vertex. False when there's nothing measured there."""
        if not self.confirmed:
            xy = self._local(e, n)
            z = self.cloud.height(xy) if z is None else (z - self.cloud.origin[2]) * self.cloud.to_feet
            if z is None:
                return False
            self.starts.append(np.array([*xy, z]))
            self.confirmed = not self.multi
            return True
        self.move(e, n)
        self._set_vertex()
        return True

    def enter(self) -> list | None:
        """Close the starts, or end the lines: [(vertices, segments)] once ended."""
        if not self.confirmed:
            self.confirmed = bool(self.starts)
            return None
        self._set_vertex()
        return self.finish()

    def finish(self) -> list | None:
        """What has been set, as lines in project coordinates; then start over."""
        out = self._joined(self.done)
        self.reset()
        return out or None

    def undo(self) -> None:
        if self._undo:
            self.done.pop()
            self.run, self.at, self.lost = self._undo.pop()
            self.tail, self._missed, self._fits = None, 0, {}
        elif self.run or (self.multi and self.confirmed):
            self._begin()
            self.confirmed = False
            if not self.multi:
                self.starts = []
        elif self.starts:
            self.starts.pop()

    def _set_vertex(self) -> None:
        section = self._section()
        if not section:
            return
        self._undo.append((list(self.run), self.at, self.lost))
        self.done.append(section)
        if self.tail is not None:
            last = self.run[self.at]
            c = self.tail[self.lead or 0, :2] - _left(self._tail_heading) * last.u[self.lead or 0]
            self.run = [_Station(self.tail, c, self._tail_heading, last.u, last.height, last.top)]
        else:
            self.run = [self.run[self.at]]
        self.tail = None
        self._forget_run()

    # Where the lines go ------------------------------------------------

    def move(self, e: float, n: float) -> bool:
        """Draw as far as the cursor. False while there's nothing to draw yet."""
        if not (self.confirmed and self.starts):
            return False
        t = self._local(e, n)
        if not self.run:
            away = t - self.starts[0][:2]
            if np.hypot(*away) < 1.5:
                return False
            self._start(away / np.hypot(*away))
        elif not self.done:  # turned back past the start: go the other way
            first = self.run[0]
            if (t - first.c) @ first.d < -2 and np.hypot(*(t - first.c)) < 10:
                self._begin()
                return self.move(e, n)
        steps = 0
        while (self.lead is not None and not self.lost and steps < 200
               and self._nearest(t) == len(self.run) - 1):
            last = self.run[-1]
            if not ((t - last.c) @ last.d > 0.25 and np.hypot(*(t - last.c)) < 60):
                break
            self._advance()
            steps += 1
        self.at = self._nearest(t)
        self._set_tail(t)
        return True

    def _nearest(self, t) -> int:
        """The station to draw up to, staying near the last one so loops don't jump."""
        lead = self.lead or 0
        apart = np.array([np.hypot(*(s.at[lead, :2] - t)) for s in self.run])
        first = max(self.at - 60, 0)
        near = first + int(apart[first:self.at + 241].argmin())
        best = int(apart.argmin())
        return near if apart[near] <= 2 * apart[best] + 0.3 else best

    def _set_tail(self, t) -> None:
        self.tail = None
        if not (self.lead is None or self.lost) or self.at != len(self.run) - 1:
            return
        last = self.run[-1]
        lead = self.lead or 0
        away = t - last.at[lead, :2]
        if np.hypot(*away) < 0.6 or (self.lead is not None and away @ last.d <= 0):
            return
        d = away / np.hypot(*away)
        xy = t + _left(d) * (last.u - last.u[lead])[:, None]
        z = [self.cloud.height(p) for p in xy]
        self.tail = np.array([[*p, last.at[i, 2] if h is None else h]
                              for i, (p, h) in enumerate(zip(xy, z))])
        self._tail_heading = d

    def _corner(self, start, e):
        """(distance, sign, part, position, height of step) of the corner nearest a start."""
        u, z = profile(self.cloud, start[:2], e, 4.0, 0.35, start[2] + 8.0)
        best = None
        for sign in (1, -1):
            f = find(u, z, sign=sign, expect=0.2, reach=CLICK_REACH + 0.2)
            if not f:
                continue
            for part, level in (("top", "ztop"), ("toe", "ztoe")):
                apart = float(np.hypot(f[part], f[level] - start[2]))
                if apart <= CLICK_REACH and (best is None or apart < best[0]):
                    at = np.array([*(start[:2] + _left(e) * f[part]), f[level]])
                    best = (apart, sign, part, at, f["height"])
        return best

    def _start(self, towards) -> None:
        """Work out which way the edge runs and which corner each start is on."""
        def agrees(e) -> int:
            score = 0
            for s in self.starts:
                here = self._corner(s, e)
                if not here:
                    continue
                for ahead in (2.0, 4.0):
                    on = self._corner(np.array([*(here[3][:2] + e * ahead), here[3][2]]), e)
                    if on and on[1:3] == here[1:3] and on[0] < 0.35:
                        score += 1
            return score

        angles = sorted(range(-40, 41, 5), key=abs)
        e = _turn(towards, max(angles, key=lambda a: agrees(_turn(towards, a))))
        n = _left(e)
        corners = [self._corner(s, e) for s in self.starts]
        taken: list = []
        self.lines, places = [], []
        for s, corner in zip(self.starts, corners):
            if corner and not any(corner[1:3] == t[1:3] and np.hypot(*(corner[3] - t[3])[:2]) < 0.2
                                  for t in taken):
                taken.append(corner)
                self.lines.append(_Line(corner[1], corner[2], corner[4]))
                places.append(corner[3])
            else:
                self.lines.append(_Line())
                places.append(s.copy())
        steps = [i for i, line in enumerate(self.lines) if line.sign]
        self.lead = max(steps, key=lambda i: self.lines[i].height) if steps else None
        at = np.array(places)
        if self.lead is None:
            c = at[0, :2]
        else:  # the slice is kept on the top of the leading step
            u, z = profile(self.cloud, at[self.lead, :2], e, 4.0, 0.35)
            f = find(u, z, sign=self.lines[self.lead].sign, expect=0.2, reach=1.2,
                     height=self.lines[self.lead].height)
            c = at[self.lead, :2] + (n * f["top"] if f else 0)
        u = (at[:, :2] - c) @ n
        height = self.lines[self.lead].height if self.lead is not None else 0.0
        top = 0.0
        if self.lead is not None:
            top = float(at[self.lead, 2]) + (height if self.lines[self.lead].part == "toe" else 0.0)
        self.run = [_Station(at, c, e, u, height, top)]
        self._forget_run()

    def _advance(self) -> None:
        """Cut one more slice ahead of the run."""
        last, lead = self.run[-1], self.lines[self.lead]
        missed, sign = self._missed, lead.sign
        recent = self.run[-16:]
        along = np.array([(s.c - last.c) @ last.d for s in recent])
        heights = np.array([s.top for s in recent])
        slope = (np.clip(np.polyfit(along, heights, 1)[0], -0.15, 0.15)
                 if len(recent) >= 8 and np.ptp(along) > 2 else 0.0)
        level = float(np.median(heights - slope * along)) + slope * STEP * (missed + 1)
        steady = (_heading(np.array([s.c for s in self.run[-20:]]))
                  if len(self.run) >= 12 else last.d)
        turns = ([(steady, a) for a in (0, 3, -3)]
                 + [(last.d, a) for a in (0, 6, -6, 12, -12, 20, -20, 30, -30)])
        best = None
        for k, (base, angle) in enumerate(turns):
            if k == 3 and best and abs(best[3]["top"]) <= 0.12:
                break  # still running straight
            e = _turn(base, angle)
            here = last.c + e * STEP * (missed + 1)
            u, z = profile(self.cloud, here, e, 4.0, 0.35, level + 2.0)
            f = find(u, z, sign=sign, expect=max(0.45 * last.height, 0.25), reach=0.7,
                     height=last.height)
            if f and f["height"] > 1.35 * lead.height + 0.1:
                # Much taller than where it was clicked: a second step close behind may have
                # been read with this one. Look again below it, for the step as clicked.
                low = np.where(z < f["ztoe"] + 1.25 * lead.height, z, np.nan)
                g = find(u, low, sign=sign, expect=max(0.45 * lead.height, 0.25), reach=0.7,
                         height=lead.height)
                if (g and abs(g["height"] - lead.height) < 0.25 * lead.height + 0.05
                        and abs(g["toe"] - f["toe"]) < 0.2):
                    f = g
            if (f and abs(f["top"]) <= 0.2 + 0.05 * missed
                    and abs(f["ztop"] - level) <= 0.3 + 0.03 * missed):
                score = abs(f["top"]) + 0.003 * abs(angle) + 0.3 * abs(f["ztop"] - level)
                if best is None or score < best[0]:
                    best = (score, here, e, f, u, z)
        if not best:
            self._missed += 1
            self.lost = self._missed >= 10
            return
        _, here, e, f, u, z = best
        c = here + _left(e) * f["top"]
        u = u - f["top"]  # measured from the top of the leading step
        height = 0.9 * last.height + 0.1 * f["height"]
        offsets, levels = last.u.copy(), last.at[:, 2].copy()
        for i, line in enumerate(self.lines):
            if i == self.lead:
                offsets[i] = f[line.part] - f["top"]
                levels[i] = f["ztop" if line.part == "top" else "ztoe"]
            elif line.sign:
                g = find(u - offsets[i], z, sign=line.sign, expect=max(0.45 * line.height, 0.2),
                         reach=0.45, height=line.height)
                if g and abs(g[line.part]) <= 0.25:
                    zz = g["ztop" if line.part == "top" else "ztoe"]
                    if abs(zz - levels[i]) <= 0.3:
                        offsets[i] += g[line.part]
                        levels[i] = zz
            else:
                near = z[(np.abs(u - offsets[i]) <= 0.2) & np.isfinite(z)]
                if len(near) and abs(np.median(near) - levels[i]) < 0.4:
                    levels[i] = np.median(near)
        at = np.c_[c + _left(e) * offsets[:, None], levels]
        # Heading over the last few feet, so a bend is followed.
        d = (_heading(np.array([s.c for s in self.run[-5:]] + [c]))
             if len(self.run) >= 4 else e)
        self.run.append(_Station(at, c, d, offsets, height, f["ztop"]))
        self._missed = 0

    # As drawn ------------------------------------------------------------

    def _fit(self, i: int) -> tuple[np.ndarray, list]:
        """Line i of the run, and its pieces. Only the last two are worked out again."""
        count, points, fitted = self._fits.get(i, (0, None, []))
        if count != len(self.run):
            toe = self.lines[i].part == "toe"  # the foot of a face is rougher than its top
            points = smooth(np.array([s.at[i] for s in self.run]), 6 if toe else 3)
            keep = fitted[:-2]
            start = keep[-1][1] if keep else 0
            fresh = pieces(points[start:], *((1.8 * TOLERANCE, 1.5 * RISE) if toe else ()))
            fitted = keep + [(a + start, b + start, m) for a, b, m in fresh]
            self._fits[i] = (len(self.run), points, fitted)
        return points, fitted

    def _section(self) -> list:
        """[(vertices, segments)] of each line from the last vertex to the cursor, in feet."""
        if not self.run or (self.at < 1 and self.tail is None):
            return []
        out = []
        for i in range(len(self.lines)):
            points, fitted = self._fit(i)
            vertices, segments = cut(points, fitted, self.at)
            if self.tail is not None:
                vertices = (vertices or [points[0]]) + [self.tail[i]]
                segments = segments + [None]
            out.append((vertices, segments))
        return out

    def _joined(self, sections: list) -> list:
        """The sections end to end, as line Features hold them."""
        if not sections:
            return []
        out = []
        for i in range(len(sections[0])):
            vertices, segments = [], []
            for section in sections:
                more, pieces_ = section[i]
                vertices += more[1 if vertices else 0:]
                segments += pieces_
            if len(vertices) < 2:
                continue
            arcs = [None if m is None else self.cloud.project(m).tolist() for m in segments]
            out.append(([self.cloud.project(v).tolist() for v in vertices],
                        arcs if any(a is not None for a in arcs) else []))
        return out

    def preview(self) -> tuple[list, list, list]:
        """(lines set, lines from there to the cursor, starts) to draw."""
        section = self._section()
        starts = [self.cloud.project(s).tolist() for s in self.starts] if not self.done else []
        return self._joined(self.done), self._joined([section] if section else []), starts
