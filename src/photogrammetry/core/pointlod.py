"""Level of detail for large point clouds.

The cloud is cut into tiles, and each tile's points are shuffled, so that the
first part of a tile is an even thinning of the whole tile. Drawing more detail
means drawing more of each tile, and only tiles near the eye need all of it.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np

TILE = 300_000  # most points in a tile
# Where each level of a tile ends, as a share of its points.
LEVELS = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
# Colour smoothing. A point takes the mean of the smallest cell round it that holds
# FEW points: fine where the cloud is thick, wider over thin ground such as pavement.
CELL = 2.0  # the smallest cell, in multiples of the tile's point spacing
FEW = 12
GROW = (1, 2, 4, 8)  # cell sizes tried, in multiples of the smallest
FAR_LEVEL = 1  # the first levels, all that is drawn from far off, skip the smallest
# Cells searched, ever wider, for a colour to give a point that has none.
FILL_CELLS = (3.0, 8.0, 25.0)
SPREAD = 1.9  # a point's width over the gap between points
_PLACE = 19  # bits for a point's place in its tile, so TILE must stay under 2 ** 19


@dataclass
class Tiles:
    """Tile i holds points start[i]:start[i + 1] of the reordered cloud."""

    start: np.ndarray  # (n + 1,)
    low: np.ndarray  # (n, 3) bounding boxes
    high: np.ndarray

    def __len__(self) -> int:
        return len(self.low)

    def ends(self, i: int) -> list[int]:
        """Where each level of tile i ends."""
        first, last = int(self.start[i]), int(self.start[i + 1])
        return [first + max(1, round((last - first) * share)) for share in LEVELS]


def build(xyz: np.ndarray, tile: int = TILE) -> tuple[np.ndarray, Tiles]:
    """(order, tiles): xyz[order] is the cloud arranged in tiles."""
    order = np.arange(len(xyz), dtype=np.uint32)
    x, y = xyz[:, 0], xyz[:, 1]

    def halve(span: tuple[int, int]) -> list[tuple[int, int]]:
        first, last = span
        part = order[first:last]
        px, py = x[part], y[part]
        across = px if np.ptp(px) >= np.ptp(py) else py
        half = (last - first) // 2
        order[first:last] = part[np.argpartition(across, half)]
        return [(first, first + half), (first + half, last)]

    done: list[tuple[int, int]] = []
    waiting = [(0, len(order))]
    with ThreadPoolExecutor(_workers()) as pool:
        while waiting:  # halve across the longer side until the tiles are small enough
            done += [span for span in waiting if span[1] - span[0] <= tile]
            big = [span for span in waiting if span[1] - span[0] > tile]
            waiting = [span for pair in pool.map(halve, big) for span in pair]
        done.sort()
        low, high = np.empty((len(done), 3)), np.empty((len(done), 3))

        def mix(i: int) -> None:
            first, last = done[i]
            part = order[first:last]
            # in place: any prefix of a tile is an even sample of it
            np.random.default_rng(i).shuffle(part)
            pts = xyz[part]
            low[i], high[i] = pts.min(axis=0), pts.max(axis=0)

        list(pool.map(mix, range(len(done))))
    start = np.array([first for first, _ in done] + [len(order)], np.int64)
    return order, Tiles(start, low, high)


def _workers() -> int:
    return max(1, min(12, (os.cpu_count() or 2) - 2))  # leave the window some room


def take(values: np.ndarray, order: np.ndarray, tiles: Tiles) -> np.ndarray:
    """values[order], a tile at a time on several threads."""
    out = np.empty((len(order), *values.shape[1:]), values.dtype)

    def one(i: int) -> None:
        first, last = int(tiles.start[i]), int(tiles.start[i + 1])
        out[first:last] = np.take(values, order[first:last], axis=0)

    _each(tiles, one, lambda done: None)
    return out


def _spacing(pts: np.ndarray) -> float:
    """Distance between neighbours over the ground, ignoring strays at the edges."""
    sample = pts[:: max(1, len(pts) // 5000), :2]
    low, high = np.percentile(sample, (1, 99), axis=0)
    return float(np.sqrt(max(np.prod(high - low), 1e-6) / len(pts)))


def spacings(xyz: np.ndarray, tiles: Tiles) -> np.ndarray:
    """The spacing between points in each tile."""
    return np.array([_spacing(xyz[tiles.start[i]:tiles.start[i + 1]]) for i in range(len(tiles))])


STEPS = 5  # widest code: 2 ** (STEPS / 2) times the narrowest


def local_widths(pts: np.ndarray, spacing: float) -> tuple[np.ndarray, float]:
    """For each point of a tile, how far apart the points are just around it: a code from 0
    to STEPS, and the spacing code 0 stands for (code k is 2 ** (k / 2) times that).

    Flat ground is thinned far more than edges, so one width for a whole tile leaves holes.
    """
    cell = 6 * spacing
    low = pts.min(axis=0)
    counts = []
    for shift in (0.0, 0.33, 0.67):  # a cell edge through a surface would halve its count
        at = np.floor((pts - low) / cell + shift).astype(np.int64)
        span = at.max(axis=0) + 1
        key = (at[:, 0] * span[1] + at[:, 1]) * span[2] + at[:, 2]
        _, where, count = np.unique(key, return_inverse=True, return_counts=True)
        counts.append(count[where.ravel()])
    # The middle of three: the most would give thin points the width of dense neighbours.
    apart = cell / np.sqrt(np.median(counts, axis=0))  # points in a cell lie on a surface
    least = float(np.median(apart)) / 1.5
    code = np.clip(np.rint(2 * np.log2(apart / least)), 0, STEPS)
    return code.astype(np.uint8), least


def widths(xyz: np.ndarray, tiles: Tiles, progress=lambda done: None) -> tuple[np.ndarray, np.ndarray]:
    """local_widths for every tile: a code for each point, and the spacing of code 0 per tile."""
    codes, least = np.zeros(len(xyz), np.uint8), np.ones(len(tiles))

    def one(i: int) -> None:
        a, b = tiles.start[i], tiles.start[i + 1]
        codes[a:b], least[i] = local_widths(xyz[a:b], _spacing(xyz[a:b]))

    _each(tiles, one, progress)
    return codes, least


def diameters(tiles: Tiles, spacing: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """How wide, on the ground, to draw each tile's points so that those drawn close up.

    A tile drawn in part has its points farther apart, so they are drawn wider. The
    graphics card turns this into pixels point by point, by its distance from the eye.
    """
    count = np.diff(tiles.start).astype(float)
    drawn = np.array([tiles.ends(i)[n - 1] - tiles.start[i] for i, n in enumerate(levels)], float)
    return SPREAD * spacing * np.sqrt(count / np.maximum(drawn, 1))


def _each(tiles: Tiles, one, progress) -> None:
    """one(i) for every tile, several at a time."""
    with ThreadPoolExecutor(_workers()) as pool:
        jobs = [pool.submit(one, i) for i in range(len(tiles))]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            progress(done / len(jobs))


def fill_blank(xyz: np.ndarray, rgb: np.ndarray, tiles: Tiles,
               progress=lambda fraction: None) -> None:
    """Colour the points that have none, in place, from those around them.

    OpenMVS writes pure white where it finds no photo to take a colour from,
    which is along the photos' edges, and so draws white lines over the site.
    Ground that really is pure white all round is left as it is.
    """
    def one(i: int) -> None:
        first, last = int(tiles.start[i]), int(tiles.start[i + 1])
        pts, colour = xyz[first:last], rgb[first:last]
        blank = (colour == 255).all(axis=1)
        if not blank.any():
            return
        spacing = _spacing(pts)
        for cell in FILL_CELLS:
            mean, count = _cell_mean(pts, colour, cell * spacing, ~blank)
            found = count > 0
            take = blank & found
            colour[take] = mean[take]
            blank &= ~found
            if not blank.any():
                break

    _each(tiles, one, progress)


def smooth_colors(xyz: np.ndarray, rgb: np.ndarray, tiles: Tiles,
                  progress=lambda fraction: None) -> np.ndarray:
    """Colours for display, each the average of the points close around it.

    A dense cloud takes each point's colour from whichever photos saw it, so
    neighbours differ and flat ground looks like confetti, hiding manholes and
    valve boxes. xyz and rgb are in tile order, as build() arranged them.
    """
    out = np.empty_like(rgb)

    def one(i: int) -> None:
        first, last = int(tiles.start[i]), int(tiles.start[i + 1])
        pts, colour = xyz[first:last], rgb[first:last]
        cell = CELL * _spacing(pts)
        far = tiles.ends(i)[FAR_LEVEL] - first
        thin = np.ones(len(pts), bool)  # not yet in a cell with enough points
        for grow in GROW:
            mean, count = _cell_mean(pts, colour, grow * cell)
            out[first:last][thin] = mean[thin]
            thin &= count < FEW
            if grow == 1:
                thin[:far] = True
            if not thin.any():
                break

    _each(tiles, one, progress)
    return out


def _cell_mean(pts: np.ndarray, colour: np.ndarray, cell: float,
               use: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For each point, the mean colour of its cell (three times as tall), counting
    only the points in use, and how many those were."""
    low = pts.min(axis=0)
    at = ((pts - low) / np.array([cell, cell, 3 * cell], np.float32)).astype(np.uint64)
    size = at.max(axis=0) + 1
    key = (at[:, 0] * size[1] + at[:, 1]) * size[2] + at[:, 2]
    # One sort of (cell, place) packed together is far quicker than an argsort.
    packed = (key << np.uint64(_PLACE)) | np.arange(len(pts), dtype=np.uint64)
    packed.sort()
    place = (packed & np.uint64((1 << _PLACE) - 1)).astype(np.intp)
    key = packed >> np.uint64(_PLACE)
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    size = np.diff(np.r_[starts, len(pts)])
    values = colour[place].astype(np.uint32)
    count = size
    if use is not None:
        used = use[place]
        values[~used] = 0
        count = np.add.reduceat(used.astype(np.intp), starts)
    total = np.add.reduceat(values, starts, axis=0)
    share = np.maximum(count, 1)[:, None]
    mean = ((total + share // 2) // share).astype(colour.dtype)
    out, held = np.empty_like(colour), np.empty(len(pts), np.intp)
    out[place] = np.repeat(mean, size, axis=0)
    held[place] = np.repeat(count, size)
    return out, held


def choose(tiles: Tiles, eye, right, up, forward, focal_px: float, width: int, height: int,
           budget: float, per_pixel: float) -> np.ndarray:
    """How many levels of each tile to draw (at least one).

    Points are shared out by the screen area each tile covers, up to per_pixel
    points for every pixel of it, and no more than budget in all.
    """
    count = np.diff(tiles.start).astype(float)
    centre = (tiles.low + tiles.high) / 2 - np.asarray(eye, float)
    radius = np.linalg.norm(tiles.high - tiles.low, axis=1) / 2
    ahead = centre @ forward
    in_view = ahead > -radius
    for axis, size in ((right, width), (up, height)):
        half = size / 2 / focal_px
        in_view &= np.abs(centre @ axis) - radius * np.hypot(1, half) <= np.maximum(ahead, 0) * half
    size = np.maximum(tiles.high - tiles.low, 1e-6)
    pixels = size[:, 0] * size[:, 1] * (focal_px / np.maximum(ahead - radius, radius * 0.25 + 1e-6)) ** 2
    pixels = np.where(in_view, np.minimum(pixels, width * height), 0.0)
    want = np.minimum(count, pixels * per_pixel)
    if want.sum() > budget:  # the same number of points per pixel everywhere, as far as each has
        low, high = 0.0, per_pixel
        for _ in range(30):
            middle = (low + high) / 2
            if np.minimum(count, pixels * middle).sum() > budget:
                high = middle
            else:
                low = middle
        want = np.minimum(count, pixels * low)
    share = want / np.maximum(count, 1)
    # The nearest level: rounding up every tile would overshoot the budget.
    edges = np.array([(a + b) / 2 for a, b in zip(LEVELS, LEVELS[1:])])
    return 1 + np.searchsorted(edges, share)
