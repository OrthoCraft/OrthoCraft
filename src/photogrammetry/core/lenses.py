"""Which photos share a lens, and the values a lens starts from."""

from __future__ import annotations

import csv
import functools
import math
from pathlib import Path

from .photos import read_photo
from .project import Photo

DIAGONAL_35MM = math.hypot(36, 24)
NAMES = ("Focal length x (px)", "Focal length y (px)", "Principal point x (px)",
         "Principal point y (px)", "K1", "K2", "P1", "P2", "K3")


# Cameras whose focal length is known better than their photo files say: (part of the
# camera's name, 35 mm equivalent, picture width) -> focal length in pixels. The P1's file
# says "35", rounded, which gives 7964 px; flights with obliques solve 8197.
KNOWN_FOCAL = {("ZenmuseP1", 35.0, 8192): 8197.0}
KNOWN_FOCAL_SIGMA = 0.001  # share of the focal length it may move for good reason


def known_focal(photo: Photo) -> float | None:
    for (camera, focal_35, width), focal in KNOWN_FOCAL.items():
        if camera in photo.camera and photo.focal_35 == focal_35 and photo.width == width:
            return focal
    return None


# Starting lens values of many cameras, in pixels: camera model, focal length in mm, photo size.
CAMERAS = Path(__file__).resolve().parents[1] / "resources" / "cameras.csv"


@functools.lru_cache(maxsize=1)
def _cameras() -> dict:
    found: dict = {}
    if not CAMERAS.is_file():  # the list is not part of every copy of the app
        return found
    with open(CAMERAS, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (float(row["focal_mm"]), int(row["width"]), int(row["height"]))
            found.setdefault(key, []).append((row["camera"].lower(), row))
    return found


def listed(photo: Photo) -> dict | None:
    """The camera list's row for this photo, if its camera, focal length and size are there."""
    if not photo.focal_mm:
        return None
    # the photo names the maker before the model; the list has the model alone
    name = photo.camera.lower()
    key = (round(photo.focal_mm, 1), photo.width, photo.height)
    own = [(model, row) for model, row in _cameras().get(key, ())
           if name == model or name.endswith(" " + model)]
    return max(own, key=lambda found: len(found[0]))[1] if own else None


def starting(photo: Photo) -> list[float]:
    """Where calibration starts: the camera list's values, or else the focal length the photo
    file records, centred, with no distortion."""
    row = listed(photo)
    if row:
        focal = known_focal(photo) or float(row["focal_px"])
        return [focal, focal, *(float(row[k]) for k in ("cx", "cy", "k1", "k2", "p1", "p2"))]
    share = photo.focal_35 / DIAGONAL_35MM if photo.focal_35 else 1.2 * 0.8
    focal = known_focal(photo) or share * math.hypot(photo.width, photo.height)
    return [focal, focal, photo.width / 2, photo.height / 2, 0, 0, 0, 0]


def group(photos: list[Photo]) -> tuple[list[int], list[list[float]]]:
    """(lens number of each photo, starting values of each lens).

    Photos from cameras with different serial numbers get lenses of their own, even
    when the model is the same. Without any number they are told apart by model."""
    number, lenses, keys = [], [], {}
    for p in photos:
        if (p.focal_35 is None or p.serial is None
                or (p.focal_mm is None and Path(p.path).is_file())):
            read = read_photo(p.path)
            p.focal_mm = p.focal_mm if p.focal_mm is not None else read.focal_mm
            p.focal_35 = p.focal_35 if p.focal_35 is not None else read.focal_35
            p.serial = read.serial or ""
        key = (p.camera, p.width, p.height, p.focal_35, p.serial)
        if key not in keys:
            keys[key] = len(lenses)
            lenses.append(starting(p))
        number.append(keys[key])
    return number, lenses
