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
FINE_REACH = 3  # pixels the small, middle-weighted pattern may move the first match
AGREE = 0.5  # pixels two of the clicked photos must place a mark within
MISS = 1.0  # pixels an automatic mark may disagree with the rest
WIDE, SURE = 12, 0.75  # second look for missed photos: searched wider, so it must be more alike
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
        return np.asarray(im.convert("RGB"))


def _plane(image: np.ndarray, channel: int, at: np.ndarray) -> np.ndarray:
    """One colour of the image at (..., 2) pixel positions; only the part needed is copied."""
    low = np.clip(np.floor(at.reshape(-1, 2).min(axis=0)).astype(int) - 2, 0, None)
    high = np.ceil(at.reshape(-1, 2).max(axis=0)).astype(int) + 3
    part = image[low[1]:high[1], low[0]:high[0], channel]
    if not part.size:
        return np.zeros(at.shape[:-1], np.float32)
    return _sample(part, at - low)


def _contrast(pictures: dict, marks: dict) -> int:
    """The colour in which the clicked spot stands out most."""
    spread = sum(np.array([_plane(pictures[k], c, np.asarray(marks[k]) + _grid(SMALL // 2)).std()
                           for c in range(3)]) for k in pictures)
    return int(np.argmax(spread))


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


def _match(search: np.ndarray, pattern: np.ndarray, weight: np.ndarray | None = None,
           alike: float = ALIKE):
    """(likeness, shift from the centre) of the best fit, or None when doubtful."""
    weight = np.ones(pattern.shape) if weight is None else weight
    total_weight = weight.sum()
    pattern = pattern - (weight * pattern).sum() / total_weight
    size = float(np.sqrt((weight * pattern ** 2).sum()))
    if size < 3 * math.sqrt(total_weight):  # featureless
        return None
    search = search.astype(np.float64)
    flipped = weight[::-1, ::-1]
    total = signal.fftconvolve(search, flipped, "valid")
    spread = signal.fftconvolve(search * search, flipped, "valid") - total * total / total_weight
    score = signal.fftconvolve(search, (weight * pattern)[::-1, ::-1], "valid") / (
        size * np.sqrt(np.maximum(spread, 1.0)))
    row, col = np.unravel_index(np.argmax(score), score.shape)
    best = float(score[row, col])
    last = score.shape[0] - 1
    if best < alike or row in (0, last) or col in (0, last):
        return None

    def peak(before, after):
        curve = before - 2 * best + after
        return 0.0 if curve >= 0 else 0.5 * (before - after) / curve

    shift = np.array([col + peak(score[row, col - 1], score[row, col + 1]),
                      row + peak(score[row - 1, col], score[row + 1, col])]) - last / 2
    return best, shift


def _middle(half: int) -> np.ndarray:
    """Weights that let the target in the middle count for more than the ground round it."""
    offsets = _grid(half)
    return np.exp(-(offsets ** 2).sum(axis=-1) / (2 * (half / 2) ** 2))


def _alike_first(cams: dict, path: str, clicks: list[str]) -> list[str]:
    """The clicked photos taken facing most like this one first; otherwise in the given order.

    A photo from a flight line flown the other way shows the target turned round,
    with other sides of things lit and in view."""
    def turned(k):
        apart = (np.trace(cams[k][0] @ cams[path][0].T) - 1) / 2
        return int(math.degrees(math.acos(float(np.clip(apart, -1, 1)))) // 45)

    return sorted(clicks, key=turned)


def _agreed(hits: list) -> np.ndarray | None:
    """One position from several clicked photos' answers, or None if no two agree."""
    if len(hits) == 1:
        return hits[0][1]
    best = []
    for _, at in hits:
        near = [h for h in hits if math.dist(h[1], at) <= AGREE]
        if (len(near), sum(h[0] for h in near)) > (len(best), sum(h[0] for h in best)):
            best = near
    if len(best) < 2:
        return None
    return np.average([at for _, at in best], axis=0, weights=[score for score, _ in best])


class Found(NamedTuple):
    marks: dict[str, list[float]]  # new auto marks, photo path to pixel
    compare: dict[str, list[float]]  # auto-mark's spot on photos marked by hand
    edge: int  # photos left out because the point is too near their edge
    why: dict[str, str] = {}  # other photos left without a mark, and the reason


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
    pictures = {k: _load(k) for k in best_placed}
    channel = _contrast(pictures, manual)

    def search(candidate, reach=REACH, alike=ALIKE):
        _, path, at, others, height = candidate
        try:
            image = _load(path)
        except OSError:
            return path, None, "Photo Can't Be Read"
        refs = _alike_first(cams, path, [r for r in best_placed if r in others])[:REFERENCES]
        shapes = {r: _shape(cams[r], cams[path], manual[r], height) for r in refs}
        refs = [r for r in refs if shapes[r] is not None]

        def look(ref, half, centre, reach, weight=None):
            offsets = _grid(half) @ np.linalg.inv(shapes[ref]).T
            hit = _match(_plane(image, channel, centre + _grid(half + reach)),
                         _plane(pictures[ref], channel, np.asarray(manual[ref]) + offsets),
                         weight, alike)
            return None if hit is None else (hit[0], centre + hit[1])

        # Find the place with the wide pattern, which the surroundings help to recognise.
        first = None
        for half in (HALF, SMALL):
            found = [hit for r in refs if (hit := look(r, half, at, reach))]
            if found:
                first = max(found, key=lambda h: h[0])[1]
                break
        if first is None:
            return path, None, "No Clear Match"
        # Then place it on the target itself, which the ground round it must not outvote.
        fine = [hit for r in refs if (hit := look(r, SMALL, first, FINE_REACH, _middle(SMALL)))]
        if not fine:
            return path, None, "No Clear Match"
        pixel = _agreed(fine)
        if pixel is None:
            return path, None, "Didn't Agree"
        return path, [float(v) for v in pixel], ""

    found, compare, why = {}, {}, {}
    with ThreadPoolExecutor(4) as pool:
        jobs = pool.map(search, candidates)
        for i, (path, pixel, reason) in enumerate(jobs):
            progress(0.05 + 0.75 * (i + 1) / len(candidates),
                     f"Looking in photo {i + 1} of {len(candidates)}")
            if pixel and not too_near(path, pixel):
                (compare if path in manual else found)[path] = pixel
            elif reason and path not in manual:
                why[path] = reason

        # Second look: the marks found so far predict the missed photos better.
        better = locate(cams, {**manual, **found}) if found else None
        again = []
        for _, path, _, others, _ in candidates:
            if better and path in why:
                at = _project(cams[path], better[0])
                if at is not None and not too_near(path, at):
                    again.append((0.0, path, at, others, better[0][2]))
        for i, (path, pixel, reason) in enumerate(
                pool.map(lambda c: search(c, WIDE, SURE), again)):
            progress(0.8 + 0.2 * (i + 1) / len(again), "Looking again in missed photos")
            if pixel and not too_near(path, pixel):
                found[path] = pixel
                del why[path]

    # Drop matches that disagree with the rest, worst first.
    while found:
        hit = locate(cams, {**manual, **found})
        if hit is None:
            break
        worst = max(found, key=lambda k: hit[1][k])
        if hit[1][worst] <= MISS:
            break
        del found[worst]
        why[worst] = "Didn't Agree"
    for path, pixel in list(compare.items()):
        hit = locate(cams, {**manual, **found, path: pixel})
        if hit is None or hit[1][path] > MISS:
            del compare[path]
    why = {k: v for k, v in why.items() if k not in skipped}
    return Found(found, compare, len(skipped), why)
