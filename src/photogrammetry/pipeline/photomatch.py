"""Photo Match: where the dense cloud doesn't agree with the photos.

The cloud is drawn as one photo saw it, coloured from photos taken from other angles, and
compared with that photo on small patches (1 - normalised cross-correlation). Where the
surface is wrong, colours brought over from the side land in the wrong place. It is not a
distance, and patches without detail can't be judged.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from scipy import ndimage

from ..core import classes
from ..core.project import UNITS, Project
from .ortho import _cameras

WIDTH = 2048  # photos are compared at about this width
PATCH = 11  # pixels
BLUR = 1.2  # pixels: fine ribs and grain would otherwise read as mismatch
DETAIL, LEAST = 100.0, 25.0  # least variance of a patch in the photo, and as coloured
SOURCES = 3  # other photos to colour from
ANGLE, NARROWEST, WIDEST = 40.0, 20.0, 60.0  # degrees between two photos' views of the ground
OVERLAP = 0.7  # most two photos' aims may be apart, as a share of the height above ground
HIDDEN = 0.15  # metres behind the nearest point: out of that photo's sight
VOXEL = 0.1  # metres: scores are gathered in cubes this size
SEEN = 2  # photos that must have judged a cube
BLOCK = 20.0  # metres: points are looked up by squares of ground
KEPT = 24  # photos held in memory


def file_of(cloud: str | Path) -> Path:
    return Path(cloud).with_name("dense_match.npz")


def load(cloud: str | Path, total: int) -> np.ndarray | None:
    """Each point's score in file order: 0 can't be judged, 1 matches to 255 not at all."""
    path = file_of(cloud)
    if not path.exists():
        return None
    try:
        with np.load(path) as saved:
            if str(saved["stamp"]) == classes.stamp(Path(cloud)) and len(saved["score"]) == total:
                return saved["score"]
    except (OSError, KeyError, ValueError):
        pass
    return None


def to_pixels(camera, points: np.ndarray, scale: float):
    """(column, row, depth) of points in a photo shrunk by scale."""
    _, _, rotation, centre, lens = camera
    p = (points - np.float32(centre)) @ np.float32(rotation).T
    depth = p[:, 2]
    safe = np.where(depth > 0.1, depth, np.inf)
    a, b = p[:, 0] / safe, p[:, 1] / safe
    fx, fy, cx, cy, k1, k2, p1, p2 = (float(v) for v in lens[:8])
    k3 = float(lens[8]) if len(lens) > 8 else 0.0
    r2 = a * a + b * b
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    u = fx * (a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)) + cx
    v = fy * (b * radial + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b) + cy
    # Far outside the picture the lens model folds back on itself.
    wild = (r2 > 1.5) | (depth <= 0.1)
    u[wild] = v[wild] = -1e6
    return u / scale, v / scale, depth


def patch_scores(photo: np.ndarray, drawn: np.ndarray, have: np.ndarray) -> np.ndarray:
    """1 - NCC of the patch round each pixel, NaN where there is too little to compare."""
    def mean(a):
        return ndimage.uniform_filter(a, PATCH)

    mask = have.astype(np.float32)
    share = mean(mask)
    weight = np.maximum(share, 1e-6)
    a, b = photo * mask, drawn * mask
    ma, mb = mean(a) / weight, mean(b) / weight
    va = mean(a * a) / weight - ma * ma
    vb = mean(b * b) / weight - mb * mb
    ncc = (mean(a * b) / weight - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-6))
    good = have & (share > 0.8) & (va > DETAIL) & (vb > LEAST)
    return np.where(good, 1 - np.clip(ncc, -1, 1), np.nan).astype(np.float32)


class _Views:
    """Each photo shrunk, with the depth of the cloud in each of its pixels."""

    def __init__(self, cameras, points, squares):
        self.cameras, self.points, self.squares = cameras, points, squares
        self.held: OrderedDict = OrderedDict()

    def near(self, camera) -> np.ndarray:
        """The points that could be in a photo: those in squares under its view."""
        corners, low, high, starts = self.squares
        u, v, depth = to_pixels(camera, corners, 1.0)
        size = self.size(camera)
        u, v = u.reshape(-1, 8), v.reshape(-1, 8)
        seen = (u.max(1) >= 0) & (v.max(1) >= 0) & (depth.reshape(-1, 8) > 0).any(1)
        seen &= (np.where(u > -1e5, u, np.inf).min(1) < size[0])
        seen &= (np.where(v > -1e5, v, np.inf).min(1) < size[1])
        parts = [np.arange(starts[i], starts[i + 1]) for i in np.flatnonzero(seen)]
        return np.concatenate(parts) if parts else np.empty(0, np.int64)

    def size(self, camera) -> tuple[int, int]:
        with Image.open(camera[0]) as image:
            return image.size

    def __getitem__(self, k: int):
        """(gray, depth, which point, how much the photo was shrunk)"""
        if k in self.held:
            self.held.move_to_end(k)
            return self.held[k]
        camera = self.cameras[k]
        with Image.open(camera[0]) as image:
            full = image.size
            scale = max(full[0] / WIDTH, 1.0)
            wide, tall = round(full[0] / scale), round(full[1] / scale)
            image.draft("L", (wide, tall))
            gray = np.asarray(image.convert("L").resize((wide, tall)), np.float32)
        gray = ndimage.gaussian_filter(gray, BLUR)
        index = self.near(camera)
        u, v, depth = to_pixels(camera, self.points[index], scale)
        inside = (u >= 0) & (u < wide - 1) & (v >= 0) & (v < tall - 1)
        index, u, v, depth = index[inside], u[inside], v[inside], depth[inside]
        order = np.argsort(-depth)  # the nearest is written last
        at = v[order].astype(np.int64) * wide + u[order].astype(np.int64)
        near = np.full(wide * tall, np.inf, np.float32)
        which = np.full(wide * tall, -1, np.int64)
        for step in (wide + 1, wide, 1, 0):  # each point covers two pixels by two
            spot = np.minimum(at + step, wide * tall - 1)
            closer = depth[order] < near[spot]
            near[spot[closer]] = depth[order][closer]
            which[spot[closer]] = index[order][closer]
        view = (gray, near.reshape(tall, wide), which.reshape(tall, wide), scale)
        self.held[k] = view
        while len(self.held) > KEPT:
            self.held.popitem(last=False)
        return view


def _squares(points: np.ndarray):
    """Points sorted by square of ground: their order, each square's box and where it starts."""
    cell = np.floor((points[:, :2] - points[:, :2].min(0)) / BLOCK).astype(np.int64)
    key = cell[:, 0] * 100_000 + cell[:, 1]
    order = np.argsort(key, kind="stable")
    _, starts = np.unique(key[order], return_index=True)
    starts = np.r_[starts, len(points)]
    sorted_points = points[order]
    low = np.minimum.reduceat(sorted_points, starts[:-1])
    high = np.maximum.reduceat(sorted_points, starts[:-1])
    corners = np.stack([np.where([i & 1, i & 2, i & 4], high, low) for i in range(8)], axis=1)
    return order, (corners.reshape(-1, 3).astype(np.float32), low, high, starts)


def score(points: np.ndarray, cameras: list, progress=lambda f, m: None) -> np.ndarray:
    """Each point's mismatch, as load() gives it. points are (n, 3) metres from the origin the
    cameras are placed from; cameras as ortho._cameras makes them."""
    progress(0.0, "Sorting the points")
    order, squares = _squares(points)
    points = points[order]
    ground = float(np.median(points[:: max(len(points) // 100_000, 1), 2]))
    centres = np.array([c[3] for c in cameras])
    # Where each photo looks: its line of sight carried down to the ground.
    aim = np.array([c[3] + c[2][2] * np.clip((ground - c[3][2]) / min(c[2][2][2], -0.2), 0, None)
                    for c in cameras])

    cube = np.floor((points - points.min(0)) / VOXEL).astype(np.int64)
    key = (cube[:, 0] << 42) | (cube[:, 1] << 21) | cube[:, 2]
    _, cube = np.unique(key, return_inverse=True)
    del key
    total = np.zeros(int(cube.max()) + 1, np.float32)
    count = np.zeros(len(total), np.uint16)

    views = _Views(cameras, points, squares)
    nearest = np.lexsort((centres[:, 1], centres[:, 0]))  # neighbours one after another
    for done, t in enumerate(nearest):
        progress(0.02 + 0.96 * done / len(nearest), f"Comparing photo {done + 1} of {len(nearest)}")
        toward = centres - aim[t]
        toward /= np.linalg.norm(toward, axis=1)[:, None]
        angle = np.degrees(np.arccos(np.clip(toward @ toward[t], -1, 1)))
        # They must look at the same ground, from an angle apart.
        reach = np.linalg.norm(centres[t] - aim[t])
        apart = np.linalg.norm(aim - aim[t], axis=1) / reach
        fit = np.flatnonzero((apart < OVERLAP) & (angle > NARROWEST) & (angle < WIDEST))
        # A good angle, and as much ground in common as can be had with it.
        fit = fit[np.argsort(np.abs(angle[fit] - ANGLE) / 20 + 2 * apart[fit])][:SOURCES]
        if not len(fit):
            continue
        gray, _, which, _ = views[t]
        rows, columns = np.nonzero(which >= 0)
        if not len(rows):
            continue
        ids = which[rows, columns]
        spots = points[ids]
        found = np.full((len(fit), len(ids)), np.nan, np.float32)
        for i, s in enumerate(fit):
            other, depth, _, scale = views[s]
            u, v, away = to_pixels(cameras[s], spots, scale)
            seen = (u > 1) & (u < other.shape[1] - 2) & (v > 1) & (v < other.shape[0] - 2)
            seen[seen] = away[seen] < depth[v[seen].astype(int), u[seen].astype(int)] + HIDDEN
            drawn = np.zeros_like(gray)
            have = np.zeros(gray.shape, bool)
            drawn[rows[seen], columns[seen]] = ndimage.map_coordinates(
                other, [v[seen] - 0.5, u[seen] - 0.5], order=1)
            have[rows[seen], columns[seen]] = True
            found[i] = patch_scores(gray, drawn, have)[rows, columns]
        judged = np.isfinite(found).any(0)
        if not judged.any():
            continue
        value = np.nanmedian(found[:, judged], axis=0)
        # One say for each photo in each cube.
        cubes, back = np.unique(cube[ids[judged]], return_inverse=True)
        mean = np.bincount(back, value) / np.bincount(back)
        total[cubes] += mean.astype(np.float32)
        count[cubes] += 1

    progress(0.99, "Saving")
    value = total[cube] / np.maximum(count[cube], 1)
    out = np.zeros(len(points), np.uint8)
    judged = count[cube] >= SEEN
    out[order[judged]] = 1 + np.round(np.clip(value[judged], 0, 1) * 254).astype(np.uint8)
    return out


def run(project: Project, progress=lambda f, m: None) -> np.ndarray:
    """Score the project's dense cloud and keep the result beside it."""
    cloud = Path(project.products.dense or "")
    results = project.results
    if not cloud.is_file() or results is None or not results.model:
        raise ValueError("Photo Match needs a dense cloud made from this project's photos.")
    cameras = _cameras(project)
    if len(cameras) < 3:
        raise ValueError("The calibrated photos can't be found. Use Relink Photos on the "
                         "Photos page.")
    progress(0.0, "Reading the dense cloud")
    origin, unit = np.array(results.model["origin"]), UNITS[project.crs.unit]
    parts = []
    with laspy.open(cloud) as reader:
        for chunk in reader.chunk_iterator(2_000_000):
            xyz = np.column_stack([chunk.x, chunk.y, chunk.z])
            parts.append(((xyz - origin) * unit).astype(np.float32))
    points = np.concatenate(parts)
    kept = np.ones(len(points), bool)
    noise = classes.noise(cloud, len(points))
    if noise is not None:
        kept &= ~noise
    out = np.zeros(len(points), np.uint8)
    out[kept] = score(points[kept], cameras, progress)
    path = file_of(cloud)
    part = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(part, score=out, stamp=classes.stamp(cloud))
    part.replace(path)
    return out
