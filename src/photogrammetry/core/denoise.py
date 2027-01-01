"""Remove noise from a dense cloud: loose points and small floating clusters.

Depth matching leaves clumps of false points above and below roofs. They are
small and don't touch the surface they copy, so the cloud is divided into small
cubes and judged by which occupied cubes touch each other.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CUBE = 0.21  # metres
CHUNK = 2_000_000  # points read at a time
# level: (how empty counts as loose, as a share of the usual surroundings;
#         the smallest cluster kept, in square metres of surface)
LEVELS = {"light": (0.04, 4.0), "medium": (0.08, 10.0), "strong": (0.14, 40.0)}


def keep_mask(xyz: np.ndarray, level: str, spacing: float = 0.0) -> np.ndarray:
    """Which points to keep. xyz and spacing (between points) are in metres."""
    cube = max(CUBE, 3 * spacing)
    keys, back, count = np.unique(_keys(xyz - xyz.min(axis=0), cube), return_inverse=True,
                                  return_counts=True)
    return _solid(keys, count, level, cube)[back]


def _keys(xyz: np.ndarray, cube: float) -> np.ndarray:
    """The cube of each point, as one number. xyz starts at zero."""
    cells = np.floor(xyz / cube).astype(np.int64) + 2
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def _solid(keys: np.ndarray, count: np.ndarray, level: str, cube: float,
           most: float = np.inf) -> np.ndarray:
    """Which occupied cubes to keep. keys is sorted; count is the points in each.
    most: the level's smallest kept cluster is lowered to this many square metres."""
    share, least = LEVELS[level]
    least = min(least, most)
    # Which cubes touch, and how many points surround each.
    first, second = [], []
    near = count.copy()
    for dx, dy, dz in ((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                       if (x, y, z) > (0, 0, 0)):
        other = keys + (dx * (1 << 42) + dy * (1 << 21) + dz)
        at = np.minimum(np.searchsorted(keys, other), len(keys) - 1)
        hit = np.flatnonzero(keys[at] == other)
        at = at[hit]
        first.append(hit)
        second.append(at)
        near[hit] += count[at]
        near[at] += count[hit]
    first, second = np.concatenate(first), np.concatenate(second)
    order = np.argsort(near)
    usual = near[order][np.searchsorted(np.cumsum(count[order]), count.sum() / 2)]
    solid = near >= share * usual
    both = solid[first] & solid[second]
    graph = coo_matrix((np.ones(int(both.sum()), np.int8), (first[both], second[both])),
                       shape=(len(keys), len(keys)))
    _, cluster = connected_components(graph, directed=False)
    cubes = np.bincount(cluster, weights=solid)
    return solid & (cubes[cluster] >= least / cube ** 2)


def raw_path(cloud: str | Path) -> Path:
    """Where the cloud is kept as it was before noise filtering."""
    cloud = Path(cloud)
    return cloud.with_name(cloud.stem + "_raw.las")


def removed_path(cloud: str | Path) -> Path:
    """Where the number of noise points removed is noted."""
    return Path(cloud).with_name("dense_noise.json")


def clean_las(source: str | Path, target: str | Path, level: str, metres: float,
              spacing: float = 0.0, progress=lambda f, message: None,
              most: float = np.inf) -> tuple[int, int]:
    """Write source without its noise to target. metres: size of the file's unit.
    Returns (points kept, points removed).

    The cloud is read a piece at a time, twice: only the count of points in each cube is
    held, so memory does not grow with the number of points."""
    import laspy

    cube = max(CUBE, 3 * spacing)
    target = Path(target)
    part = target.with_name(target.stem + ".part.las")  # never leave a half-written cloud
    with laspy.open(source) as reader:
        total, low = reader.header.point_count, np.array(reader.header.mins)

    def keys_of(points) -> np.ndarray:
        xyz = np.column_stack([points.x, points.y, points.z])
        return _keys(((xyz - low) * metres).astype(np.float32), cube)

    keys, count = np.empty(0, np.int64), np.empty(0, np.int64)
    if level in LEVELS and total:
        pieces: list = []
        done = held = 0
        with laspy.open(source) as reader:
            for points in reader.chunk_iterator(CHUNK):
                pieces.append(np.unique(keys_of(points), return_counts=True))
                held += len(pieces[-1][0])
                done += len(points)
                progress(0.4 * done / total, "Finding the noise")
                if held > max(4 * CHUNK, 2 * len(keys)) or done >= total:
                    keys, count = _added([(keys, count), *pieces])
                    pieces, held = [], 0
        progress(0.45, "Finding the noise")
        solid = _solid(keys, count, level, cube, most)

    kept = done = 0
    with laspy.open(source) as reader, laspy.open(part, mode="w", header=reader.header) as writer:
        for points in reader.chunk_iterator(CHUNK):
            done += len(points)
            if level in LEVELS:
                points = points[solid[np.searchsorted(keys, keys_of(points))]]
            writer.write_points(points)
            kept += len(points)
            progress(0.6 + 0.4 * done / total, "Saving the point cloud")
    part.replace(target)
    return kept, total - kept


def _added(pieces: list) -> tuple[np.ndarray, np.ndarray]:
    """One (keys, counts) out of several."""
    keys = np.concatenate([k for k, _ in pieces])
    count = np.concatenate([c for _, c in pieces])
    keys, back = np.unique(keys, return_inverse=True)
    return keys, np.bincount(back, weights=count, minlength=len(keys)).astype(np.int64)


def refilter(cloud: str | Path, level: str, metres: float, spacing: float = 0.0,
             progress=lambda f, message: None) -> tuple[int, int]:
    """Filter a cloud again at another level, always starting from the unfiltered points."""
    raw = raw_path(cloud)
    if not raw.exists():
        part = raw.with_suffix(".part")
        shutil.copyfile(cloud, part)
        part.replace(raw)
    return clean_las(raw, cloud, level, metres, spacing, progress)
