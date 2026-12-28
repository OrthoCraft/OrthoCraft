"""The dense cloud read a block at a time around the places asked about.

Lengths here are in feet, whatever the project uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import classes, model3d, pointlod
from .project import UNITS

FOOT = 0.3048
CELL, BLOCK = 2.0, 40.0  # the points are looked up in cells, fetched a block at a time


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


def from_model(model, unit: str) -> Cloud:
    """The cloud the 3D view holds, without its noise."""
    bad = None if model.cls is None else model.cls == classes.NOISE
    return Cloud(np.asarray(model.data.points), model.tiles, model.origin, unit, bad)
