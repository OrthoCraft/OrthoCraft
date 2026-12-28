"""Contour lines cut from the triangles of the ground surface, so they agree with the LandXML
surface and keep to its breaklines; and keeping them, with the ones left out of exports."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

METHOD = 4  # raise when the same inputs would give other lines
LEAST = 5  # vertices: shorter lines are left out


def of_tin(points: np.ndarray, faces: np.ndarray, interval: float, base: float = 0.0,
           least: int = LEAST) -> list[tuple[float, np.ndarray]]:
    """(height, (n, 2) east and north) of every contour line across a TIN."""
    if not len(faces) or not interval > 0:
        return []
    z = points[:, 2]
    low, high = z[faces].min(axis=1), z[faces].max(axis=1)
    # A level crosses a triangle when some corner is below it and some corner is not.
    first = np.floor((low - base) / interval).astype(np.int64) + 1
    count = np.maximum(np.floor((high - base) / interval).astype(np.int64) - first + 1, 0)
    if count.sum() > 5_000_000 or (count.any() and np.ptp(z) / interval > 2000):
        raise ValueError("That interval makes too many contours. Use a bigger one.")
    face = np.repeat(np.arange(len(faces)), count)
    if not len(face):
        return []
    level = first[face] + np.arange(len(face)) - np.repeat(np.cumsum(count) - count, count)
    height = base + level * interval
    corner = faces[face]
    sides = np.stack([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]], axis=1)
    above = z[sides] >= height[:, None, None]
    crossed = sides[above[:, :, 0] != above[:, :, 1]]  # two sides of each, in pairs
    crossed = np.sort(crossed, axis=1)
    height, level = np.repeat(height, 2), np.repeat(level, 2)
    # One vertex for each side and level, shared by the two triangles beside it.
    key = np.column_stack([level, crossed])
    _, at, vertex = np.unique(key, axis=0, return_index=True, return_inverse=True)
    a, b = points[crossed[at, 0]], points[crossed[at, 1]]
    t = (height[at] - a[:, 2]) / (b[:, 2] - a[:, 2])
    xy = a[:, :2] + (b[:, :2] - a[:, :2]) * t[:, None]

    ends = vertex.reshape(-1, 2).tolist()
    beside: list = [[] for _ in range(len(at))]
    for a_, b_ in ends:
        beside[a_].append(b_)
        beside[b_].append(a_)
    used = [False] * len(at)
    lines = []
    # Open lines from their ends first; what is left are closed rings.
    starts = sorted(range(len(at)), key=lambda i: len(beside[i]) != 1)
    for start in starts:
        if used[start]:
            continue
        chain, here = [start], start
        used[start] = True
        while True:
            on = next((n for n in beside[here] if not used[n]), None)
            if on is None:
                break
            used[on] = True
            chain.append(on)
            here = on
        if len(chain) > 2 and start in beside[here]:
            chain.append(start)
        line = xy[chain]
        apart = np.r_[True, np.hypot(*np.diff(line, axis=0).T) > 1e-6]  # a level on a corner
        line = line[apart]
        if len(line) >= max(least, 2):
            lines.append((round(float(height[at[start]]), 6), line))
    return lines


# How far along a line its wiggles are evened out, and the most a line may move, in feet.
SMOOTHING = {"Off": (0.0, 0.0), "Light": (1.5, 0.5), "Strong": (4.0, 1.5)}


def smoothed(lines: list, level: str, foot: float = 1.0, fixed=None) -> list:
    """The lines with their jags evened out.

    No point moves further than the level allows, or half way to a line of another height,
    so lines stay by their ground and don't cross. Ends stay put. fixed(xy) says which
    points must not move, such as those on a wall. foot is a foot in the lines' units.
    """
    along, most = (v * foot for v in SMOOTHING[level])
    if not along or not lines:
        return lines
    step = along / 3
    dense = []
    for _, xy in lines:
        pieces = np.maximum(np.ceil(np.hypot(*np.diff(xy, axis=0).T) / step), 1).astype(int)
        dense.append(np.vstack([xy[:1]] + [a + (b - a) * (np.arange(1, n + 1) / n)[:, None]
                                           for a, b, n in zip(xy[:-1], xy[1:], pieces)]))
    heights = np.concatenate([np.full(len(xy), h) for (h, _), xy in zip(lines, dense)])
    every = np.vstack(dense)
    room = np.full(len(every), most)
    for height in np.unique(heights):
        mine = heights == height
        if not mine.all():
            apart = cKDTree(every[~mine]).query(every[mine], distance_upper_bound=2 * most)[0]
            room[mine] = np.minimum(most, 0.45 * apart)
    out, at = [], 0
    reach = 9  # three standard deviations, at three points to each
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / 3) ** 2)
    weight /= weight.sum()
    for (height, _), xy in zip(lines, dense):
        allowed, at = room[at:at + len(xy)].copy(), at + len(xy)
        ring = len(xy) > 3 and np.allclose(xy[0], xy[-1])
        if ring:
            round_ = xy[:-1]
            wide = round_[np.arange(-reach, len(round_) + reach) % len(round_)]
        else:  # turned about each end, so that a straight end stays straight
            k = min(reach, len(xy) - 1)
            wide = np.vstack([2 * xy[0] - xy[k:0:-1], xy, 2 * xy[-1] - xy[-2:-k - 2:-1]])
            wide = np.pad(wide, ((reach - k, reach - k), (0, 0)), mode="edge")
        even = np.column_stack([np.convolve(wide[:, c], weight, "valid") for c in (0, 1)])
        if ring:
            even = np.vstack([even, even[:1]])
        else:
            allowed[[0, -1]] = 0
        if fixed is not None:
            allowed[fixed(xy)] = 0
        move = even - xy
        far = np.maximum(np.hypot(*move.T), 1e-12)
        new = xy + move * np.minimum(1, allowed / far)[:, None]
        if ring:
            new[-1] = new[0]
        out.append((height, _thinned(new, 0.04 * foot)))
    return out


def _thinned(xy: np.ndarray, off: float) -> np.ndarray:
    """The line without the points it can lose and stay within off of where it was."""
    keep = np.zeros(len(xy), bool)
    keep[[0, -1]] = True
    spans = [(0, len(xy) - 1)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        along, rel = xy[b] - xy[a], xy[a + 1:b] - xy[a]
        length = float(np.hypot(*along))
        away = (np.abs(rel[:, 0] * along[1] - rel[:, 1] * along[0]) / length if length > 1e-9
                else np.hypot(*rel.T))
        k = int(away.argmax())
        if away[k] > off:
            keep[a + 1 + k] = True
            spans += [(a, a + 1 + k), (a + 1 + k, b)]
    return xy[keep]


def signature(cloud: Path, interval: float, spacing: float, breaklines: list,
              smoothing: str = "Off", ground: str = "") -> str:
    """Changes when the lines would: another cloud, interval, spacing, smoothing or
    breaklines, or other points being ground (ground: a fingerprint of which are)."""
    made = hashlib.sha1(f"{METHOD} {cloud.stat().st_mtime_ns} {interval:g} {spacing:g} {smoothing} {ground}".encode())
    for name, run in breaklines:
        made.update(name.encode())
        made.update(np.round(run, 4).tobytes())
    return made.hexdigest()


def left_out_again(old: list, old_out: set, new: list, near: float) -> set:
    """The new lines that stand where lines left out before stood."""
    out: set = set()
    for i in old_out:
        height, xy = old[i]
        tree = cKDTree(xy)
        for j, (h, line) in enumerate(new):
            if h == height and np.median(tree.query(line)[0]) <= near:
                out.add(j)
    return out


def save(path: Path, lines: list, out: set, made: str, areas: list = ()) -> None:
    sizes = np.array([len(xy) for _, xy in lines], np.int64)
    part = path.with_name(path.stem + ".part.npz")
    np.savez(part, heights=np.array([h for h, _ in lines]), sizes=sizes,
             xy=np.vstack([xy for _, xy in lines]) if lines else np.empty((0, 2)),
             out=np.array(sorted(out), np.int64), made=made,
             area_sizes=np.array([len(a) for a in areas], np.int64),
             areas=np.vstack(areas) if len(areas) else np.empty((0, 2)))
    part.replace(path)


def load_areas(path: Path) -> list:
    """The areas interpolated across (see classedit.Ground.cells_within)."""
    with np.load(path) as data:
        if "area_sizes" not in data.files or not len(data["area_sizes"]):
            return []
        return np.split(data["areas"], np.cumsum(data["area_sizes"])[:-1])


def load(path: Path) -> tuple[list, set, str]:
    with np.load(path) as data:
        ends = np.cumsum(data["sizes"])
        parts = np.split(data["xy"], ends[:-1]) if len(ends) else []
        lines = [(float(h), xy) for h, xy in zip(data["heights"], parts)]
        return lines, set(data["out"].tolist()), str(data["made"])
