"""Elevations read from a point cloud, for snapping lines drawn in plan."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np

from .project import UNITS

CELL = 0.075  # metres
MAX_CELLS = 60_000_000
REACH = 0.15  # metres: how far from the click a measured point may be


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
            for chunk in reader.chunk_iterator(1_000_000):
                col = ((np.asarray(chunk.x) - low[0]) / cell).astype(np.int64)
                row = ((np.asarray(chunk.y) - low[1]) / cell).astype(np.int64)
                index = np.clip(row, 0, shape[0] - 1) * shape[1] + np.clip(col, 0, shape[1] - 1)
                cells, back = np.unique(index, return_inverse=True)
                total[cells] += np.bincount(back, np.asarray(chunk.z) - low[2])
                count[cells] += np.bincount(back).astype(np.int32)
                seen += len(chunk)
                progress(seen / max(head.point_count, 1))
        height = np.full(total.shape, np.nan, np.float32)
        has = count > 0
        height[has] = total[has] / count[has]
        self.grid = height.reshape(shape)
        self.count = count.reshape(shape)  # points in each cell
        self.low, self.cell = low, cell
        self.reach = REACH / UNITS[unit]

    def sample(self, e: float, n: float) -> float | None:
        """The height at (e, n) from points within reach of it, or None."""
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
        # The closest few cells: enough to steady the noise, without reaching across a curb.
        order = np.argsort(apart[near])[:5]
        return float(np.median(part[rows[near][order], cols[near][order]]) + self.low[2])
