"""Edge Cleanup: find the stray points of a finished dense cloud and mark them as noise.

Nothing in the cloud is changed. Which points are strays is kept beside it (dense_noise.npz);
whatever reads the classes sees them as class 7, and deleting that file brings them all back.

A point is a stray if it has far fewer close neighbours than the points around it, if it is in
a small clump that touches nothing else, or if it stands off the flat surface its neighbours
lie on. A real wall face has neighbours of its own on it, so it stays.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import laspy
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import classes, pointlod
from .project import UNITS

FOOT = 0.3048
BLOCK, MARGIN = 40.0, 10.0  # feet: judged a block at a time, seeing this far past its edges
# level: (sparser than the points around by this; feet off a flat surface; smallest clump kept)
LEVELS = {"normal": (2.5, 0.15, 150), "strong": (1.8, 0.10, 500)}
NEAR = 16  # neighbours looked at


def strays(p: np.ndarray, level: str = "normal") -> np.ndarray:
    """Which of these points (positions in feet) are strays."""
    sparse, off, least = LEVELS[level]
    n = len(p)
    if n <= NEAR:
        return np.zeros(n, bool)
    d, i = cKDTree(p).query(p, NEAR + 1)
    far = d[:, -1]
    bad = far > sparse * np.median(far[i], axis=1)
    reach = d[:, 1:] < min(3 * float(np.median(far)), 0.3)
    rows = np.repeat(np.arange(n), NEAR)[reach.ravel()]
    cols = i[:, 1:][reach]
    touching = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), (n, n))
    part = connected_components(touching, directed=False)[1]
    bad |= np.bincount(part)[part] < least
    for a in range(0, n, 200_000):  # the neighbours' plane, a piece at a time to save memory
        q = p[i[a:a + 200_000, 1:]]
        middle = q.mean(1)
        q = q - middle[:, None]
        size, axes = np.linalg.eigh(np.matmul(q.transpose(0, 2, 1), q) / NEAR)
        apart = np.abs(((p[a:a + 200_000] - middle) * axes[:, :, 0]).sum(1))
        bad[a:a + 200_000] |= (apart > off) & (np.sqrt(np.abs(size[:, 0])) < off / 3)
    return bad


def find(xyz: np.ndarray, level: str, progress=lambda fraction: None,
         changed: tuple | None = None, before: np.ndarray | None = None) -> np.ndarray:
    """Which points of a whole cloud (positions in feet) are strays, a block at a time.

    changed: (low x, low y, high x, high y) of the only ground whose points are not as
    they were when before was found; blocks that can't see it keep what before says."""
    low = xyz[:, :2].min(0)
    cell = ((xyz[:, :2] - low) / BLOCK).astype(np.int32)
    wide, tall = (int(v) + 1 for v in cell.max(0))
    key = cell[:, 1] * wide + cell[:, 0]
    del cell
    order = np.argsort(key, kind="stable")
    start = np.searchsorted(key[order], np.arange(wide * tall + 1))
    del key
    bad = np.zeros(len(xyz), bool) if before is None else before.copy()

    def one(column: int, row: int) -> None:
        own = order[start[row * wide + column]:start[row * wide + column + 1]]
        corner = low + np.array([column, row]) * BLOCK
        parts = [own]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                c, r = column + dc, row + dr
                if (dc or dr) and 0 <= c < wide and 0 <= r < tall:
                    at = order[start[r * wide + c]:start[r * wide + c + 1]]
                    xy = xyz[at, :2]
                    parts.append(at[((xy >= corner - MARGIN) & (xy < corner + BLOCK + MARGIN))
                                    .all(1)])
        every = np.concatenate(parts)
        local = (xyz[every] - np.array([*corner, 0], np.float32)).astype(np.float64)
        bad[own] = strays(local, level)[:len(own)]

    blocks = [(c, r) for r in range(tall) for c in range(wide)
              if start[r * wide + c + 1] > start[r * wide + c]]
    if changed is not None and before is not None:
        from_, to = np.array(changed[:2]) - MARGIN, np.array(changed[2:]) + MARGIN
        blocks = [b for b in blocks if (low + np.array(b) * BLOCK <= to).all()
                  and (low + (np.array(b) + 1) * BLOCK >= from_).all()]
    with ThreadPoolExecutor(min(pointlod._workers(), 6)) as pool:
        jobs = [pool.submit(one, *b) for b in blocks]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            progress(done / len(jobs))
    return bad


def run(cloud: str | Path, unit: str, level: str,
        progress=lambda fraction, message: None, changed: tuple | None = None) -> dict:
    """Mark the strays of the cloud file at the given level, or "off" to unmark them all.

    changed: (low x, low y, high x, high y) in the cloud's units of the only ground changed
    since it was last marked at this level; the rest isn't looked at again.
    Points classified by hand are left as they are. Returns {"level", "marked", "total"}.
    """
    cloud = Path(cloud)
    if level == "off":
        classes.noise_file(cloud).unlink(missing_ok=True)
        return {"level": "off", "marked": 0, "total": 0}
    stamp = classes.stamp(cloud)
    with laspy.open(cloud) as reader:
        total = reader.header.point_count
        low = np.floor(np.array(reader.header.mins, float))
        xyz = np.empty((total, 3), np.float32)
        at = 0
        for chunk in reader.chunk_iterator(4_000_000):
            end = at + len(chunk)
            for k, axis in enumerate((chunk.x, chunk.y, chunk.z)):
                xyz[at:end, k] = (np.asarray(axis) - low[k]) * (UNITS[unit] / FOOT)
            at = end
            progress(0.15 * at / total, "Reading points")
    before = None
    if changed is not None:
        if classes.noise_level(cloud)[0] == level:
            before = classes.noise(cloud, total)
        to_feet = UNITS[unit] / FOOT
        changed = tuple((np.array(changed, float) - np.tile(low[:2], 2)) * to_feet)
    bad = find(xyz, level, lambda f: progress(0.15 + 0.83 * f, "Looking for stray points"),
               changed, before)
    bad &= ~classes.by_hand_mask(cloud, total)
    progress(0.99, "Saving")
    classes.save_noise(cloud, stamp, bad, level)
    return {"level": level, "marked": int(bad.sum()), "total": total}
