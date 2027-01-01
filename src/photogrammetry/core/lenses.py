"""Which photos share a lens, and the values a lens starts from."""

from __future__ import annotations

import csv
import functools
import json
import math
import os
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


RESOURCES = Path(__file__).resolve().parents[1] / "resources"
# Starting lens values of many cameras, in pixels: camera model, focal length in mm, photo size.
CAMERAS = RESOURCES / "cameras.csv"
COLUMNS = ("camera", "focal_mm", "width", "height", "focal_px", "cx", "cy", "k1", "k2", "k3",
           "p1", "p2")
# Sensor widths in mm by maker and model: OpenSfM's list, then our own additions over it.
SENSORS = (RESOURCES / "sensors_opensfm.json", RESOURCES / "sensors_added.json")


def saved_file() -> Path:
    """The cameras this person kept from their own calibrations."""
    return Path(os.environ.get("APPDATA") or Path.home()) / "OrthoCraft" / "cameras.csv"


def _key(row: dict) -> tuple[float, int, int]:
    return float(row["focal_mm"]), int(row["width"]), int(row["height"])


def _read(path: Path) -> dict:
    found: dict = {}
    if not path.is_file():  # neither list is part of every copy of the app
        return found
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                found.setdefault(_key(row), []).append((row["camera"].lower(), row))
    except (OSError, KeyError, ValueError):
        return {}  # a damaged file must not stop calibration
    return found


@functools.lru_cache(maxsize=1)
def _cameras() -> dict:
    return _read(CAMERAS)


def _match(table: dict, photo: Photo) -> dict | None:
    if not photo.focal_mm:
        return None
    # the photo names the maker before the model; a list may have the model alone
    name = photo.camera.lower()
    key = (round(photo.focal_mm, 1), photo.width, photo.height)
    own = [(model, row) for model, row in table.get(key, ())
           if name == model or name.endswith(" " + model)]
    return max(own, key=lambda found: len(found[0]))[1] if own else None


def listed(photo: Photo) -> dict | None:
    """Lens values for this photo's camera, focal length and size: the ones saved here from
    a calibration, or else the camera list's."""
    return _match(_read(saved_file()), photo) or _match(_cameras(), photo)


def save(rows: list[dict]) -> None:
    """Keep these cameras, in place of any saved before for the same camera and lens."""
    path = saved_file()
    new = {(r["camera"].lower(), _key(r)) for r in rows}
    old = [row for found in _read(path).values() for model, row in found
           if (model, _key(row)) not in new]
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".tmp")
    with open(part, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(old + rows)
    part.replace(path)


def solved(project) -> list[tuple[Photo, int, dict]]:
    """(a photo of the lens, how many photos, the calibration's values as a list row) for
    each lens whose camera and focal length the photos record."""
    r = project.results
    found = (r.model or {}).get("lenses") or []
    photo = {p.name: p for p in project.photos}
    out = []
    for k, lens in enumerate(found):
        own = [photo[c.photo] for c in r.cameras
               if c.calibrated and c.lens == k and c.photo in photo]
        if not own or not own[0].camera or not own[0].focal_mm:
            continue
        fx, fy, cx, cy, k1, k2, p1, p2, k3 = [*lens, *[0] * 9][:9]
        out.append((own[0], len(own), {
            "camera": own[0].camera, "focal_mm": round(own[0].focal_mm, 1),
            "width": own[0].width, "height": own[0].height,
            "focal_px": round((fx + fy) / 2, 2), "cx": round(cx, 2), "cy": round(cy, 2),
            **{n: float(f"{v:.8g}") for n, v in
               (("k1", k1), ("k2", k2), ("k3", k3), ("p1", p1), ("p2", p2))}}))
    return out


def from_list(photo: Photo, row: dict) -> bool:
    """Whether any distortion value is still the camera list's own, so not ours to share."""
    start = _match(_cameras(), photo)
    return bool(start) and any(
        float(start[n]) and math.isclose(float(start[n]), row[n], rel_tol=1e-6)
        for n in ("k1", "k2", "p1", "p2"))


@functools.lru_cache(maxsize=1)
def _sensors() -> dict:
    found: dict = {}
    for path in SENSORS:
        try:
            with open(path, encoding="utf-8") as f:
                found.update({name.lower(): float(width) for name, width in json.load(f).items()})
        except (OSError, ValueError, AttributeError):
            pass
    return found


def sensor_width(camera: str) -> float | None:
    """In mm, for "Maker Model" as the photo names it."""
    return _sensors().get(camera.lower())


def starting(photo: Photo) -> list[float]:
    """Where calibration starts: the camera list's values, or else the focal length the photo
    file records, centred, with no distortion."""
    row = listed(photo)
    if row:
        focal = known_focal(photo) or float(row["focal_px"])
        return [focal, focal, *(float(row[k]) for k in ("cx", "cy", "k1", "k2", "p1", "p2"))]
    share = photo.focal_35 / DIAGONAL_35MM if photo.focal_35 else 1.2 * 0.8
    focal = share * math.hypot(photo.width, photo.height)
    sensor = sensor_width(photo.camera)
    if not photo.focal_35 and photo.focal_mm and sensor:  # the sensor's width is the long side
        focal = photo.focal_mm / sensor * max(photo.width, photo.height)
    focal = known_focal(photo) or focal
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
