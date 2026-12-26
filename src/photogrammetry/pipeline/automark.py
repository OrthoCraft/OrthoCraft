"""Help with marking ground points, using the cameras calibration found.

Live differences while clicking, a warning when the clicks can't pin down a
height, and auto-mark: finding the spot the user clicked in the other photos.
"""

from __future__ import annotations

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from scipy import ndimage, signal

from ..core import adjust as ba
from ..core import crs as crs_mod
from ..core.project import UNITS, GroundPoint, Project

HALF = 30  # the pattern is (2 * HALF + 1) pixels square
SMALL = 12  # tried when the large one fails: a nail on a kerb is lost among the edges
REACH = 6  # pixels searched either side of where calibration puts the spot
ALIKE = 0.65  # correlation needed to accept a match
MISS = 2.0  # pixels an automatic mark may disagree with the rest
MOST = 60  # photos tried per point, the best placed first
REFERENCES = 3
EDGE = 0.10  # auto-mark leaves this much of every side of a photo alone
NARROW = 0.2  # click photos closer together than this, per flying height, are weak


def cameras(project: Project) -> dict[str, tuple]:
    """Photo path to (rotation, centre, lens), centres measured from the model origin."""
    results = project.results
    if not results.model or results.simulated or project.crs.is_local:
        return {}
    origin = np.array(results.model["origin"])
    lenses = np.array(results.model["lenses"], float)
    path = {Path(p.path).name: p.path for p in project.photos}
    return {path[c.photo]: (np.array(c.rotation).reshape(3, 3), np.array(c.computed) - origin,
                            lenses[c.lens])
            for c in results.cameras if c.rotation and c.photo in path}


def locate(cams: dict, marks: dict):
    """(position from the model origin, miss per mark in pixels), or None."""
    seen = [(k, v) for k, v in marks.items() if k in cams]
    if len(seen) < 2:
        return None
    R, C, lens = (np.array([cams[k][i] for k, _ in seen]) for i in range(3))
    hit = ba.triangulate(R, C, lens, np.array([v for _, v in seen], float))
    return None if hit is None else (hit[0], dict(zip([k for k, _ in seen], hit[1])))


def calculated(cams: dict, point: GroundPoint, path: str) -> list[float] | None:
    """Where the marks put the point on this photo, or None."""
    found = locate(cams, point.marks) if path in cams else None
    if found is None:
        return None
    pixel = _project(cams[path], found[0])
    if pixel is None or not (0 <= pixel[0] <= 2 * cams[path][2][2] and 0 <= pixel[1] <= 2 * cams[path][2][3]):
        return None
    return [float(pixel[0]), float(pixel[1])]


def near_edge(at, width: int, height: int) -> bool:
    across, down = max(EDGE * width, HALF + 5), max(EDGE * height, HALF + 5)
    return not (across < at[0] < width - across and down < at[1] < height - down)


def preview(project: Project, point: GroundPoint, cams: dict):
    """(east, north, height off the surveyed point, clicks used) from the current cameras."""
    found = locate(cams, point.marks)
    if found is None:
        return None
    off = found[0] + np.array(project.results.model["origin"]) - (point.e, point.n, point.z)
    return float(off[0]), float(off[1]), float(off[2]), len(found[1])


def stats(project: Project, point: GroundPoint, cams: dict) -> dict | None:
    """How well the marks agree, in project units (errors in x = east, y = north, z = up).

    Uses the calibrated cameras as they are, so it follows the marks straight away.
    """
    seen = [(k, v) for k, v in point.marks.items() if k in cams]
    found = locate(cams, point.marks)
    if found is None:
        return None
    X = found[0]
    R, C, lens = (np.array([cams[k][i] for k, _ in seen]) for i in range(3))
    xy = np.array([v for _, v in seen], float)
    uv, parts = ba.see(R, C, lens, np.repeat(X[None], len(seen), 0))
    residual = uv - xy
    variance = float(np.sum(residual ** 2) / max(2 * len(seen) - 3, 1))
    # How the pixels move when the point does, for its theoretical error.
    step = 1e-3 * max(float(np.median(parts[0][:, 2])), 1.0) * 1e-2
    J = np.stack([(ba.see(R, C, lens, np.repeat((X + d)[None], len(seen), 0))[0] - uv) / step
                  for d in np.eye(3) * step], axis=2).reshape(-1, 3)
    sigma = np.sqrt(np.clip(np.diag(np.linalg.pinv(J.T @ J)) * variance, 0, None))
    ray = np.einsum("nji,nj->ni", R, np.column_stack([ba.undistort(lens, xy),
                                                     np.ones(len(seen))]))
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    off = X - C
    across = off - np.sum(off * ray, axis=1, keepdims=True) * ray
    worst = across[np.abs(across).argmax(axis=0), range(3)]
    computed = X + np.array(project.results.model["origin"])
    initial = np.array([point.e, point.n, point.z])
    return {"marks": len(seen), "variance": variance, "theoretical": sigma, "ray": worst,
            "computed": computed, "initial": initial, "error": computed - initial,
            "miss": {k: float(np.linalg.norm(r)) for (k, _), r in zip(seen, residual)}}


def narrow(project: Project, point: GroundPoint, photos: dict) -> bool:
    """Whether the marked photos were all taken from nearly the same place."""
    marked = [photos[k] for k in point.marks if k in photos]
    if len(marked) < 2 or project.crs.is_local:
        return False
    at = [crs_mod.photo_position(p, project.crs) for p in marked]
    heights = [p.rel_alt for p in marked if p.rel_alt]
    if not heights or any(a is None for a in at):
        return False
    apart = max(math.dist(a[:2], b[:2]) for a, b in itertools.combinations(at, 2))
    return apart * UNITS[project.crs.unit] < NARROW * float(np.median(heights))


# Auto-mark ----------------------------------------------------------------

def _load(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def _sample(image: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Brightness at (..., 2) pixel positions; pixel centres are at half numbers."""
    return ndimage.map_coordinates(image, [at[..., 1] - 0.5, at[..., 0] - 0.5], order=1,
                                   mode="nearest", output=np.float32)


def _project(camera, X: np.ndarray):
    """Pixel of X in the camera, or None when it is behind or far outside."""
    R, C, lens = camera
    at = R @ (X - C)
    if at[2] <= 0 or math.hypot(at[0], at[1]) / at[2] > 1.2:
        return None
    return ba.see(R[None], C[None], lens[None], X[None])[0][0]


def _shape(ref, other, pixel: np.ndarray, height: float):
    """2x2 map from offsets around the reference mark to offsets in the other photo."""
    R, C, lens = ref
    shape = np.empty((2, 2))
    for axis in range(2):
        ends = []
        for side in (-HALF, HALF):
            moved = np.array(pixel, float)
            moved[axis] += side
            ideal = ba.undistort(lens[None], moved[None])[0]
            ray = R.T @ np.array([ideal[0], ideal[1], 1.0])
            if ray[2] > -1e-3:
                return None
            end = _project(other, C + ray * (height - C[2]) / ray[2])
            if end is None:
                return None
            ends.append(end)
        shape[:, axis] = (ends[1] - ends[0]) / (2 * HALF)
    return shape if abs(np.linalg.det(shape)) > 0.2 else None


def _grid(half: int) -> np.ndarray:
    line = np.arange(-half, half + 1.0)
    return np.stack(np.meshgrid(line, line), axis=-1)


def _match(search: np.ndarray, pattern: np.ndarray):
    """(likeness, shift from the centre) of the best fit, or None when doubtful."""
    pattern = pattern - pattern.mean()
    size = float(np.linalg.norm(pattern))
    if size < 3 * pattern.shape[0]:  # featureless
        return None
    search = search.astype(np.float64)
    ones = np.ones(pattern.shape)
    total = signal.fftconvolve(search, ones, "valid")
    spread = signal.fftconvolve(search * search, ones, "valid") - total * total / pattern.size
    score = signal.fftconvolve(search, pattern[::-1, ::-1], "valid") / (
        size * np.sqrt(np.maximum(spread, 1.0)))
    row, col = np.unravel_index(np.argmax(score), score.shape)
    best = float(score[row, col])
    last = score.shape[0] - 1
    if best < ALIKE or row in (0, last) or col in (0, last):
        return None

    def peak(before, after):
        curve = before - 2 * best + after
        return 0.0 if curve >= 0 else 0.5 * (before - after) / curve

    shift = np.array([col + peak(score[row, col - 1], score[row, col + 1]),
                      row + peak(score[row - 1, col], score[row + 1, col])]) - last / 2
    return best, shift


class Found(NamedTuple):
    marks: dict[str, list[float]]  # new auto marks, photo path to pixel
    compare: dict[str, list[float]]  # auto-mark's spot on photos marked by hand
    edge: int  # photos left out because the point is too near their edge


def find(project: Project, point: GroundPoint, progress) -> Found:
    """Find the hand-marked spot in other photos.

    Photos already marked by hand are searched too, for comparison: each one
    using only the other hand marks, so it can't just find the user's own click.
    """
    cams = cameras(project)
    manual = {k: v for k, v in point.marks.items() if k not in point.auto and k in cams}
    start = locate(cams, manual)
    if start is None:
        raise ValueError("Mark the point by hand on at least 2 calibrated photos first.")
    size = {p.path: (p.width, p.height) for p in project.photos}

    def off_centre(path, at):
        return math.hypot(at[0] - size[path][0] / 2, at[1] - size[path][1] / 2)

    skipped = set()

    def too_near(path, at) -> bool:
        width, height = size[path]
        if not near_edge(at, width, height):
            return False
        if 0 <= at[0] <= width and 0 <= at[1] <= height:
            skipped.add(path)
        return True

    # (photo, predicted pixel, the hand marks to search with, height there)
    candidates, comparing = [], []
    for photo in project.photos:
        k = photo.path
        if not photo.enabled or k not in cams:
            continue
        others = {m: v for m, v in manual.items() if m != k}
        fix = start if k not in manual else locate(cams, others)
        at = None if fix is None else _project(cams[k], fix[0])
        if at is None or too_near(k, at):
            continue
        (comparing if k in manual else candidates).append((off_centre(k, at), k, at, others, fix[0][2]))
    candidates = sorted(candidates, key=lambda c: c[:2])[:MOST] + comparing

    best_placed = sorted(manual, key=lambda k: off_centre(k, manual[k]))
    progress(0.02, "Reading your marked photos")
    pictures = {k: _load(k) for k in best_placed[:REFERENCES + 1]}

    def search(candidate):
        _, path, at, others, height = candidate
        try:
            image = _load(path)
        except OSError:
            return path, None
        best = None
        for half in (HALF, SMALL):
            area = _sample(image, at + _grid(half + REACH))
            for ref in [r for r in best_placed if r in others][:REFERENCES]:
                shape = _shape(cams[ref], cams[path], manual[ref], height)
                if shape is None:
                    continue
                offsets = _grid(half) @ np.linalg.inv(shape).T
                hit = _match(area, _sample(pictures[ref], np.asarray(manual[ref]) + offsets))
                if hit and (best is None or hit[0] > best[0]):
                    best = hit
            if best:
                break
        return path, None if best is None else [float(v) for v in at + best[1]]

    found, compare = {}, {}
    with ThreadPoolExecutor(4) as pool:
        jobs = pool.map(search, candidates)
        for i, (path, pixel) in enumerate(jobs):
            progress(0.05 + 0.95 * (i + 1) / len(candidates),
                     f"Looking in photo {i + 1} of {len(candidates)}")
            if pixel and not too_near(path, pixel):
                (compare if path in manual else found)[path] = pixel

    # Drop matches that disagree with the rest, worst first.
    while found:
        hit = locate(cams, {**manual, **found})
        if hit is None:
            break
        worst = max(found, key=lambda k: hit[1][k])
        if hit[1][worst] <= MISS:
            break
        del found[worst]
    for path, pixel in list(compare.items()):
        hit = locate(cams, {**manual, **found, path: pixel})
        if hit is None or hit[1][path] > MISS:
            del compare[path]
    return Found(found, compare, len(skipped))
