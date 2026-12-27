"""Elevations read from a point cloud, for snapping lines drawn in plan."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np

from . import classes
from .project import UNITS

CELL = 0.075  # metres
MAX_CELLS = 60_000_000
REACH = 0.15  # metres: how far from the click a measured point may be
STEP = 0.04  # metres of height difference near a click, beyond any slope, that is a step.
# Paved ground on real clouds stays under 0.02, and a 6 inch curb gives 0.04 or more.


class CloudHeights:
    """A fine grid of the cloud's mean height per cell; empty where nothing was measured."""

    def __init__(self, path: str | Path, unit: str, progress=lambda f: None):
        with laspy.open(path) as reader:
            head = reader.header
            low, high = np.array(head.mins, float), np.array(head.maxs, float)
            cell = CELL / UNITS[unit]
            size = high[:2] - low[:2]
            cell = max(cell, float(np.sqrt(size[0] * size[1] / MAX_CELLS)))
            shape = (int(size[1] / cell) + 1, int(size[0] / cell) + 1)
            total = np.zeros(shape[0] * shape[1])
            count = np.zeros(shape[0] * shape[1], np.int32)
            seen = 0
            marked = classes.noise(Path(path), head.point_count)  # strays have no say
            for chunk in reader.chunk_iterator(1_000_000):
                use = slice(None) if marked is None else ~marked[seen:seen + len(chunk)]
                col = ((np.asarray(chunk.x)[use] - low[0]) / cell).astype(np.int64)
                row = ((np.asarray(chunk.y)[use] - low[1]) / cell).astype(np.int64)
                index = np.clip(row, 0, shape[0] - 1) * shape[1] + np.clip(col, 0, shape[1] - 1)
                cells, back = np.unique(index, return_inverse=True)
                total[cells] += np.bincount(back, np.asarray(chunk.z)[use] - low[2])
                count[cells] += np.bincount(back).astype(np.int32)
                seen += len(chunk)
                progress(seen / max(head.point_count, 1))
        height = np.full(total.shape, np.nan, np.float32)
        has = count > 0
        height[has] = total[has] / count[has]
        self.grid = height.reshape(shape)
        self.count = count.reshape(shape)  # points in each cell
        self.low, self.cell = low, cell
        self.reach, self.least = REACH / UNITS[unit], STEP / UNITS[unit]

    def _near(self, e: float, n: float):
        """(east, north, height) of the measured cells within reach, from (e, n), nearest first."""
        col, row = (e - self.low[0]) / self.cell, (n - self.low[1]) / self.cell
        r = int(np.ceil(self.reach / self.cell))
        r0, c0 = int(row) - r, int(col) - r
        part = self.grid[max(r0, 0):max(r0 + 2 * r + 1, 0), max(c0, 0):max(c0 + 2 * r + 1, 0)]
        if not part.size:
            return None
        rows, cols = np.nonzero(~np.isnan(part))
        if not len(rows):
            return None
        apart = np.hypot(rows + max(r0, 0) + 0.5 - row, cols + max(c0, 0) + 0.5 - col) * self.cell
        near = apart <= self.reach
        if not near.any():
            return None
        rows, cols = rows[near], cols[near]
        order = np.argsort(apart[near])
        rows, cols = rows[order], cols[order]
        return ((cols + max(c0, 0) + 0.5 - col) * self.cell,
                (rows + max(r0, 0) + 0.5 - row) * self.cell, part[rows, cols].astype(float))

    def sample(self, e: float, n: float) -> float | None:
        """The height at (e, n) from points within reach of it, or None."""
        found = self._near(e, n)
        # The closest few cells: enough to steady the noise, without reaching across a curb.
        return None if found is None else float(np.median(found[2][:5].astype(np.float32))
                                                + self.low[2])

    def step(self, e: float, n: float) -> float | None:
        """How much heights near (e, n) differ, when that looks like a curb or wall; else None.

        Stray cells are ignored. What a plane explains is a ramp or a bank, not a step. A
        plane also hides about half of a real step, which STEP allows for."""
        found = self._near(e, n)
        if found is None or len(found[2]) < 6:
            return None
        east, north, z = found
        plane = np.column_stack([east, north, np.ones(len(z))])
        left = z - plane @ np.linalg.lstsq(plane, z, rcond=None)[0]
        if np.subtract(*np.percentile(left, (90, 10))) < self.least:
            return None
        return float(np.subtract(*np.percentile(z, (90, 10))))


class LoadedHeights(CloudHeights):
    """The same heights, from a cloud that is already at hand: nothing to read or prepare.

    cloud is a core.featureline.Cloud of the file at path. Only the points around each asked
    place are looked at, in the same cells CloudHeights would have made.
    """

    def __init__(self, cloud, path: str | Path, unit: str):
        with laspy.open(path) as reader:  # the header alone
            low, high = np.array(reader.header.mins, float), np.array(reader.header.maxs, float)
        size = high[:2] - low[:2]
        self.low = low
        self.cell = max(CELL / UNITS[unit], float(np.sqrt(size[0] * size[1] / MAX_CELLS)))
        self.reach, self.least = REACH / UNITS[unit], STEP / UNITS[unit]
        self.cloud = cloud

    def _near(self, e: float, n: float):
        col, row = (e - self.low[0]) / self.cell, (n - self.low[1]) / self.cell
        r = int(np.ceil(self.reach / self.cell))
        scale, origin = self.cloud.to_feet, self.cloud.origin
        q = self.cloud.near(self.cloud.local(e, n), (self.reach + 2 * self.cell) * scale)
        if not len(q):
            return None
        world = q.astype(float) / scale + origin
        cols = ((world[:, 0] - self.low[0]) / self.cell).astype(np.int64) - (int(col) - r)
        rows = ((world[:, 1] - self.low[1]) / self.cell).astype(np.int64) - (int(row) - r)
        side = 2 * r + 1
        inside = (cols >= 0) & (cols < side) & (rows >= 0) & (rows < side)
        cells = rows[inside] * side + cols[inside]
        count = np.bincount(cells, minlength=side * side)
        found = np.flatnonzero(count)
        z = np.bincount(cells, world[inside, 2] - self.low[2], side * side)[found] / count[found]
        east = (found % side + int(col) - r + 0.5 - col) * self.cell
        north = (found // side + int(row) - r + 0.5 - row) * self.cell
        apart = np.hypot(east, north)
        order = np.argsort(apart)
        order = order[apart[order] <= self.reach]
        if not len(order):
            return None
        return east[order], north[order], z[order]
