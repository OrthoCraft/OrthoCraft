"""Image positions from, and to, a file.

Reads a table of positions (for example PPK results) or DJI's timestamp file
(.MRK). Positions are latitude and longitude with ellipsoid height in metres.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .gcp import read_rows
from .project import Photo


@dataclass
class Geotag:
    lat: float
    lon: float
    alt: float
    acc_h: float | None = None
    acc_v: float | None = None
    flag: int | None = None  # the .MRK line's own fix: 50 fixed, 34 float, 16 single


SOURCES = {"": "Photo file", "mrk": "DJI .MRK file", "table": "Position file", "typed": "Typed in"}


def place(photo: Photo, source: str, flag: int | None = None) -> None:
    """Note that a photo's position now comes from elsewhere. Its own fix and accuracy
    described the old position, so they go; the caller sets the new accuracy."""
    if not photo.source:
        photo.replaced_flag = photo.rtk_flag
    photo.source, photo.rtk_flag = source, flag
    photo.acc_h = photo.acc_v = None


def reset(photo: Photo) -> None:
    """Forget the position and everything said about it."""
    photo.lat = photo.lon = photo.alt = photo.acc_h = photo.acc_v = None
    photo.source, photo.rtk_flag, photo.replaced_flag = "", None, None


def apply(photos: list[Photo], tags: dict[str, Geotag], source: str,
          accuracy: tuple[float, float] | None = None) -> None:
    """Give photos the positions read from a file. accuracy: (horizontal, vertical) metres
    for positions the file gives none for."""
    for p in photos:
        tag = tags.get(p.path)
        if tag:
            place(p, source, tag.flag)
            p.lat, p.lon, p.alt = tag.lat, tag.lon, tag.alt
            p.acc_h, p.acc_v = tag.acc_h, tag.acc_v
            if accuracy:
                p.acc_h, p.acc_v = p.acc_h or accuracy[0], p.acc_v or accuracy[1]


_HEADERS = {
    "name": {"image", "name", "filename", "file", "photo", "imagename", "image name", "file name"},
    "lat": {"lat", "latitude"},
    "lon": {"lon", "long", "longitude", "lng"},
    "alt": {"alt", "altitude", "height", "h", "ellh", "ellipsoid height", "ellipsoidal height"},
    "acc_h": {"acc_h", "accuracy horz", "horizontal accuracy", "accuracy h"},
    "acc_v": {"acc_v", "accuracy vert", "vertical accuracy", "accuracy v"},
}
_DEFAULT_ORDER = ("name", "lat", "lon", "alt", "acc_h", "acc_v")


def read(path: str | Path, photos: list[Photo]) -> tuple[dict[str, Geotag], list[str]]:
    """Geotags keyed by photo path, and a message for every row not used."""
    if Path(path).suffix.lower() == ".mrk":
        return _read_mrk(Path(path), photos)
    return _read_table(path, photos)


def write(path: str | Path, photos: list[Photo]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(("image", "latitude", "longitude", "altitude", "acc_h", "acc_v"))
        for p in photos:
            if p.geolocated:
                out.writerow((p.name, f"{p.lat:.9f}", f"{p.lon:.9f}",
                              "" if p.alt is None else f"{p.alt:.3f}",
                              "" if p.acc_h is None else f"{p.acc_h:.3f}",
                              "" if p.acc_v is None else f"{p.acc_v:.3f}"))


def _read_table(path, photos):
    rows = read_rows(path)
    order = _DEFAULT_ORDER
    if rows:
        found = [next((k for k, names in _HEADERS.items() if c.strip().lower() in names), "")
                 for c in rows[0]]
        if {"name", "lat", "lon", "alt"} <= set(found):
            order, rows = found, rows[1:]
    by_name = {}
    for p in photos:
        by_name[p.name.lower()] = p
        by_name[Path(p.name).stem.lower()] = p
    tags, problems = {}, []
    for row in rows:
        values = dict(zip(order, row))
        photo = by_name.get(Path(values.get("name", "")).name.lower())
        if photo is None:
            problems.append(f"No photo named {values.get('name', '?')}")
            continue
        try:
            tag = Geotag(float(values["lat"]), float(values["lon"]), float(values["alt"]))
            for key in ("acc_h", "acc_v"):
                if values.get(key):
                    setattr(tag, key, float(values[key]))
            if not all(math.isfinite(v) for v in (tag.alt, tag.acc_h, tag.acc_v)
                       if v is not None):
                raise ValueError("not a finite number")
        except (KeyError, ValueError):
            problems.append(f"Couldn't read the position of {photo.name}")
            continue
        if not (-90 <= tag.lat <= 90 and -180 <= tag.lon <= 180):
            problems.append(f"{photo.name}: not a latitude and longitude")
            continue
        tags[photo.path] = tag
    return tags, problems


def _read_mrk(path: Path, photos):
    """One line per exposure, numbered like the _0001 at the end of DJI names.

    Numbering restarts with each flight, so only photos in the .MRK file's own
    folder are matched, unless none of the photos are there.
    """
    local = [p for p in photos if Path(p.path).parent == path.resolve().parent] or photos
    by_number = {}
    for p in local:
        m = re.search(r"_(\d{4})(?:_[A-Z])?$", Path(p.name).stem)
        if m:
            number = int(m.group(1))
            by_number[number] = None if number in by_number else p
    tags, problems = {}, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        number = re.match(r"\s*(\d+)\s", line)
        lat = re.search(r"([+-]?[\d.]+),Lat", line)
        lon = re.search(r"([+-]?[\d.]+),Lon", line)
        alt = re.search(r"([+-]?[\d.]+),Ellh", line)
        if not (number and lat and lon and alt):
            continue
        photo = by_number.get(int(number.group(1)))
        if photo is None:
            problems.append(f"No single photo for exposure {number.group(1)}")
            continue
        tag = Geotag(float(lat.group(1)), float(lon.group(1)), float(alt.group(1)))
        if not (-90 <= tag.lat <= 90 and -180 <= tag.lon <= 180):
            problems.append(f"{photo.name}: not a latitude and longitude")
            continue
        std = re.search(r"Ellh,?\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)", line)
        if std:
            north, east, up = (float(v) for v in std.groups())
            tag.acc_h, tag.acc_v = max(north, east), up
        fix = re.search(r"(\d+),Q\b", line)
        tag.flag = int(fix.group(1)) if fix else None
        tags[photo.path] = tag
    return tags, problems
