"""The surface model from the dense cloud: every point, on a fine grid.

Walls, roof edges and kerbs are already sharp in the cloud, so the job here is not to lose
them: keep the upper points of each small cell and smooth only across a few cells.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from ..core import classes
from . import roofedges

CELL = 0.04  # metres
MOST = 80_000_000  # cells; larger sites get larger cells
TOP = 0.08  # metres below a cell's highest point that still count as its surface
ROOFED = 0.2  # metres: a cell with points this much higher close on two opposite sides
BELOW = 0.4  # is under them, if it lies this far below (metres)
MEDIAN = {"off": 1, "sharp": 3, "medium": 5, "smooth": 7}  # cells


def _chunks(path: Path, origin: np.ndarray, unit: float, extra: np.ndarray):
    """The cloud, piece by piece, in metres from the origin."""
    import laspy

    with laspy.open(path) as reader:
        marked = classes.noise(path, reader.header.point_count)  # strays stay out
        done = 0
        for c in reader.chunk_iterator(2_000_000):
            points = np.column_stack([np.asarray(c.x), np.asarray(c.y), np.asarray(c.z)])
            if marked is not None:
                points = points[~marked[done:done + len(c)]]
            done += len(c)
            yield (points - origin) * unit
    if len(extra):
        yield extra


def build(path: Path, origin: np.ndarray, unit: float, extra: np.ndarray, reach: float,
          noise_filter: bool = False, smoothing: str = "medium", gutters: bool = False,
          finest: float = CELL):
    """Returns (grid, trusted, cell, low, high). extra points (the control) are added.

    The grid runs south to north; low is the outer corner of its first cell.
    gutters adds a sixth grid, to lay photos on: its roofs reach over their gutters."""
    # The extent, ignoring the few points that strayed far away.
    some = np.concatenate([points[::50, :2] for points in _chunks(path, origin, unit, extra)])
    low, high = np.percentile(some, [0.05, 99.95], axis=0)
    low, high = low - reach, high + reach
    cell = max(finest, float(np.sqrt(np.prod(high - low) / MOST)))
    columns, rows = np.ceil((high - low) / cell).astype(int) + 1

    def cells(points):
        column, row = np.floor((points[:, :2] - low) / cell).astype(np.int64).T
        inside = (column >= 0) & (column < columns) & (row >= 0) & (row < rows)
        return row[inside] * columns + column[inside], points[inside, 2].astype(np.float32)

    top = np.full(rows * columns, -np.inf, np.float32)
    for points in _chunks(path, origin, unit, extra):
        key, z = cells(points)
        np.maximum.at(top, key, z)
    total = np.zeros(rows * columns, np.float32)  # of depths below the top, which stay small
    number = np.zeros(rows * columns, np.int32)
    for points in _chunks(path, origin, unit, extra):
        key, z = cells(points)
        depth = top[key] - z
        near = depth < TOP
        np.add.at(total, key[near], depth[near])
        np.add.at(number, key[near], 1)
    have = (number > 0).reshape(rows, columns)
    if not have.any():
        raise ValueError("The dense cloud is empty. Run Dense Point Cloud again.")
    total /= np.maximum(number, 1)
    grid = (top - total).reshape(rows, columns)
    del top, total, number

    _cover(grid, have, cell)  # first: a sparse roof over seen ground looks like spikes
    if noise_filter:
        _drop_spikes(grid, have, cell)
    _fill(grid, have, cell)
    size = MEDIAN[smoothing]
    if size > 1:
        grid = ndimage.median_filter(grid, size)
    if smoothing == "smooth":
        grid = ndimage.gaussian_filter(grid, 1.5)
    grid, _, drawn = roofedges.straighten(grid, cell)  # after smoothing, which would round them
    near = ndimage.distance_transform_edt(~have) * cell <= reach
    made = grid, ndimage.binary_fill_holes(near), cell, low, low + np.array([columns, rows]) * cell
    return (*made, drawn) if gutters else made


def _nearest(grid: np.ndarray, have: np.ndarray) -> np.ndarray:
    where = ndimage.distance_transform_edt(~have, return_distances=False, return_indices=True)
    return grid[tuple(where)]


def _cover(grid: np.ndarray, have: np.ndarray, cell: float) -> None:
    """A thinned roof has cells with no point of its own, and cells that only hold the ground
    seen under its eave. Both take the roof's height, in place. A cell beside an edge has the
    roof on one side only, and stays as it is."""
    high = np.where(have, grid, -np.inf).astype(np.float32)
    reach = max(int(round(ROOFED / cell)), 1)
    rows, columns = high.shape
    around = np.full(high.shape, -np.inf, np.float32)

    def beside(down: int, across: int) -> np.ndarray:
        """The highest point within reach going one way."""
        out = np.full(high.shape, -np.inf, np.float32)
        for k in range(1, reach + 1):
            r, c = k * down, k * across
            into = out[max(-r, 0):rows - max(r, 0), max(-c, 0):columns - max(c, 0)]
            np.maximum(into, high[max(r, 0):rows + min(r, 0), max(c, 0):columns + min(c, 0)],
                       out=into)
        return out

    for down, across in ((0, 1), (1, 0), (1, 1), (1, -1)):
        both = beside(down, across)
        np.minimum(both, beside(-down, -across), out=both)
        np.maximum(around, both, out=around)
    empty = ~have & np.isfinite(around)
    under = have & (around > high + BELOW)
    grid[empty | under] = around[empty | under]
    have |= empty


def _fill(grid: np.ndarray, have: np.ndarray, cell: float) -> None:
    """Heights for the empty cells, in place."""
    nearest = _nearest(np.where(have, grid, 0), have)
    # A pinhole takes the middle of its neighbours.
    pin = ~have & ndimage.binary_closing(have, np.ones((3, 3)))
    grid[pin] = ndimage.median_filter(nearest, 5)[pin]
    # A wider gap is mostly ground hidden beside a building: give it the lower height nearby,
    # so the roof edge stays sharp instead of sloping down.
    gap = ~have & ~pin
    grid[gap] = ndimage.minimum_filter(nearest, int(round(3.0 / cell)) | 1)[gap]


def _drop_spikes(grid: np.ndarray, have: np.ndarray, cell: float) -> None:
    """Mark small spikes and pits as empty, in place. A pole or a wall is left alone."""
    step = max(int(round(0.2 / cell)), 1)
    coarse = _nearest(np.where(have, grid, 0), have)[::step, ::step]
    around = ndimage.median_filter(coarse, 7)
    around = np.repeat(np.repeat(around, step, 0), step, 1)[:grid.shape[0], :grid.shape[1]]
    odd = have & (np.abs(grid - around) > 1.0)
    labels, _ = ndimage.label(odd)
    small = np.bincount(labels.ravel()) * cell ** 2 < 0.5
    small[0] = False
    # The point of a roof stands alone like a spike in what is around it, but it runs level
    # into the rest of the roof.
    heights = np.where(have, grid, 0)  # empty cells hold infinities
    for axis, way in ((0, 1), (0, -1), (1, 1), (1, -1)):
        beside = np.roll(have & ~odd, way, axis)
        level = np.abs(np.roll(heights, way, axis) - heights) < 0.15
        small[labels[odd & beside & level]] = False
    have[small[labels]] = False
