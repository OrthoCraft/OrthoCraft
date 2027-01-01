"""The classes of the dense cloud's points, as pipeline/classify.py left them."""
from __future__ import annotations

import json
from pathlib import Path

import laspy
import numpy as np
from scipy import ndimage

from . import densereport
from .project import UNITS, Project

NEVER, UNCLASSIFIED, GROUND, LOW, MEDIUM, HIGH, BUILDING, NOISE = 0, 1, 2, 3, 4, 5, 6, 7
NAMES = {NEVER: "Never Classified", UNCLASSIFIED: "Unclassified", GROUND: "Ground", LOW: "Low Vegetation",
         MEDIUM: "Medium Vegetation", HIGH: "High Vegetation", BUILDING: "Building",
         NOISE: "Low Noise"}
BRIDGED = 1.0  # metres: gaps in the ground up to about this wide are filled from their edges


def file_of(cloud: Path) -> Path:
    return cloud.with_name("dense_classes.npz")


def stamp(cloud: Path) -> str:
    stat = cloud.stat()
    return json.dumps([stat.st_size, stat.st_mtime_ns])


def held(cloud: Path) -> list[tuple[Path, dict]]:
    """The classes files that belong to the cloud as it is, to be carried to a changed one."""
    found, now = [], stamp(cloud)
    for path in (file_of(cloud), cloud.with_name("dense_classes_auto.npz")):
        if path.exists():
            with np.load(path) as saved:
                if str(saved["stamp"]) == now:
                    found.append((path, {k: saved[k] for k in saved.files}))
    return found


def carry(cloud: Path, files: list, stayed: np.ndarray, added: int) -> None:
    """Save held() classes for the changed cloud: the points that stayed, in order, then
    the added ones, never classified."""
    for path, saved in files:
        every = np.concatenate([saved["classes"][stayed], np.full(added, NEVER, np.uint8)])
        figures = json.loads(str(saved["figures"]))
        counts = np.bincount(every, minlength=8)
        figures["counts"] = {str(c): int(counts[c]) for c in NAMES}
        part = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(part, **dict(saved, classes=every, stamp=stamp(cloud),
                                         figures=json.dumps(figures)))
        part.replace(path)


def noise_file(cloud: Path) -> Path:
    """The stray points core/edgeclean.py found, kept apart from the classes."""
    return cloud.with_name("dense_noise.npz")


def version(cloud: str | Path) -> str:
    """Changes when the cloud is written again or its strays are marked differently."""
    cloud = Path(cloud)
    marks = noise_file(cloud)
    return f"{cloud}|{cloud.stat().st_mtime}|{marks.stat().st_mtime_ns if marks.exists() else ''}"


def noise(cloud: Path, total: int | None = None) -> np.ndarray | None:
    """Which points are marked as strays, or None if this cloud hasn't been cleaned up."""
    path = noise_file(cloud)
    if not path.exists():
        return None
    try:
        with np.load(path) as saved:
            if str(saved["stamp"]) != stamp(cloud):
                return None
            count = int(saved["total"])
            if total is not None and count != total:
                return None
            return np.unpackbits(saved["bits"], count=count).astype(bool)
    except (OSError, KeyError, ValueError):
        return None


def noise_level(cloud: Path) -> tuple[str, int]:
    """("off", "normal" or "strong", points marked) as the cloud stands."""
    marked = noise(cloud)
    if marked is None:
        return "off", 0
    with np.load(noise_file(cloud)) as saved:
        return str(saved["level"]), int(marked.sum())


def save_noise(cloud: Path, made: str, marked: np.ndarray, level: str) -> None:
    part = noise_file(cloud).with_name("dense_noise.tmp.npz")
    np.savez_compressed(part, stamp=made, total=len(marked), bits=np.packbits(marked),
                        level=level)
    part.replace(noise_file(cloud))


def by_hand_mask(cloud: Path, total: int) -> np.ndarray:
    """Which points were given their class by hand."""
    now, before = file_of(cloud), cloud.with_name("dense_classes_auto.npz")
    if now.exists() and before.exists():
        with np.load(now) as a, np.load(before) as b:
            if str(a["stamp"]) == str(b["stamp"]) == stamp(cloud) and len(a["classes"]) == total:
                return a["classes"] != b["classes"]
    return np.zeros(total, bool)


def automatic(cloud: Path, total: int) -> np.ndarray | None:
    """The classes as they were before any were given by hand, or None if none have been."""
    before = cloud.with_name("dense_classes_auto.npz")
    if before.exists():
        with np.load(before) as held:
            if str(held["stamp"]) == stamp(cloud) and len(held["classes"]) == total:
                return held["classes"]
    return None


def load(project: Project) -> tuple[np.ndarray, dict] | None:
    """(class of each point, figures), or None if this cloud hasn't been classified."""
    cloud = densereport.cloud_of(project)
    if cloud is None or not file_of(cloud).exists():
        return None
    try:
        with np.load(file_of(cloud)) as saved:
            if str(saved["stamp"]) != stamp(cloud):
                return None  # the cloud was made or filtered again
            found, figures = saved["classes"], json.loads(str(saved["figures"]))
        marked = noise(cloud, len(found))
        if marked is not None:
            found[marked] = NOISE
            counts = np.bincount(found, minlength=8)
            figures["counts"] = {str(c): int(counts[c]) for c in NAMES}
        return found, figures
    except (OSError, KeyError, ValueError):
        return None


def ground_grid(project: Project, west: float, north: float, cell: float,
                shape: tuple[int, int]) -> np.ndarray | None:
    """Mean height of the ground points in each cell of a north-up grid (project units), NaN
    where no ground was seen. None if the cloud isn't classified."""
    found = load(project)
    if found is None:
        return None
    classes, done = found[0], 0
    total, count = np.zeros(shape[0] * shape[1]), np.zeros(shape[0] * shape[1], np.int64)
    with laspy.open(densereport.cloud_of(project)) as reader:
        for chunk in reader.chunk_iterator(4_000_000):
            ground = classes[done:done + len(chunk)] == GROUND
            done += len(chunk)
            column = ((np.asarray(chunk.x)[ground] - west) / cell).astype(np.int64)
            row = ((north - np.asarray(chunk.y)[ground]) / cell).astype(np.int64)
            inside = (column >= 0) & (column < shape[1]) & (row >= 0) & (row < shape[0])
            at = row[inside] * shape[1] + column[inside]
            total += np.bincount(at, np.asarray(chunk.z)[ground][inside], len(total))
            count += np.bincount(at, minlength=len(count))
    with np.errstate(invalid="ignore"):
        z = (total / count).reshape(shape)
    have = count.reshape(shape) > 0
    if not have.any():
        return z
    # Close narrow gaps only: under a building or a wide tree the ground stays unknown.
    steps = max(int(round(BRIDGED / 2 / (cell * UNITS[project.crs.unit]))), 1)
    closed = ndimage.binary_erosion(ndimage.binary_dilation(have, iterations=steps),
                                    iterations=steps, border_value=1)
    nearest = ndimage.distance_transform_edt(~have, return_distances=False, return_indices=True)
    return np.where(have | closed, z[tuple(nearest)], np.nan)
