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
# level: (how empty counts as loose, as a share of the usual surroundings;
#         the smallest cluster kept, in square metres of surface)
LEVELS = {"light": (0.04, 4.0), "medium": (0.08, 10.0), "strong": (0.14, 40.0)}


def keep_mask(xyz: np.ndarray, level: str, spacing: float = 0.0) -> np.ndarray:
    """Which points to keep. xyz and spacing (between points) are in metres."""
    share, least = LEVELS[level]
    cube = max(CUBE, 3 * spacing)
    cells = np.floor((xyz - xyz.min(axis=0)) / cube).astype(np.int64) + 2
    key = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
    del cells
    keys, back, count = np.unique(key, return_inverse=True, return_counts=True)
    del key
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
    return (solid & (cubes[cluster] >= least / cube ** 2))[back]


def raw_path(cloud: str | Path) -> Path:
    """Where the cloud is kept as it was before noise filtering."""
    cloud = Path(cloud)
    return cloud.with_name(cloud.stem + "_raw.las")


def removed_path(cloud: str | Path) -> Path:
    """Where the number of noise points removed is noted."""
    return Path(cloud).with_name("dense_noise.json")


def clean_las(source: str | Path, target: str | Path, level: str, metres: float,
              spacing: float = 0.0, progress=lambda f, message: None) -> tuple[int, int]:
    """Write source without its noise to target. metres: size of the file's unit.
    Returns (points kept, points removed)."""
    import laspy

    progress(0.05, "Reading the point cloud")
    las = laspy.read(source)
    xyz = np.column_stack([las.x, las.y, las.z])
    xyz = ((xyz - xyz.min(axis=0)) * metres).astype(np.float32)
    progress(0.3, "Finding the noise")
    keep = keep_mask(xyz, level, spacing) if level in LEVELS else np.ones(len(xyz), bool)
    del xyz
    progress(0.8, "Saving the point cloud")
    total = len(keep)
    las.points = las.points[keep]
    target = Path(target)
    part = target.with_name(target.stem + ".part.las")  # never leave a half-written cloud
    las.write(part)
    part.replace(target)
    return int(keep.sum()), total - int(keep.sum())


def refilter(cloud: str | Path, level: str, metres: float, spacing: float = 0.0,
             progress=lambda f, message: None) -> tuple[int, int]:
    """Filter a cloud again at another level, always starting from the unfiltered points."""
    raw = raw_path(cloud)
    if not raw.exists():
        part = raw.with_suffix(".part")
        shutil.copyfile(cloud, part)
        part.replace(raw)
    return clean_las(raw, cloud, level, metres, spacing, progress)
