"""Contour lines cut from the triangles of the ground surface, so they agree with the LandXML
surface and keep to its breaklines; and keeping them, with the ones left out of exports."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

METHOD = 3  # raise when the same inputs would give other lines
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


def signature(cloud: Path, interval: float, spacing: float, breaklines: list) -> str:
    """Changes when the lines would: other classes, interval, spacing or breaklines."""
    made = hashlib.sha1(f"{METHOD} {cloud.stat().st_mtime_ns} {interval:g} {spacing:g}".encode())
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


def save(path: Path, lines: list, out: set, made: str) -> None:
    sizes = np.array([len(xy) for _, xy in lines], np.int64)
    part = path.with_name(path.stem + ".part.npz")
    np.savez(part, heights=np.array([h for h, _ in lines]), sizes=sizes,
             xy=np.vstack([xy for _, xy in lines]) if lines else np.empty((0, 2)),
             out=np.array(sorted(out), np.int64), made=made)
    part.replace(path)


def load(path: Path) -> tuple[list, set, str]:
    with np.load(path) as data:
        ends = np.cumsum(data["sizes"])
        parts = np.split(data["xy"], ends[:-1]) if len(ends) else []
        lines = [(float(h), xy) for h, xy in zip(data["heights"], parts)]
        return lines, set(data["out"].tolist()), str(data["made"])
