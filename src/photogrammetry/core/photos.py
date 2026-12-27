"""Read photo metadata: EXIF for all cameras, plus DJI's XMP tags."""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

from .project import Photo

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".tif", ".tiff"}

_IFD_EXIF = 0x8769
_IFD_GPS = 0x8825
_XMP_LIMIT = 512 * 1024


def find_photos(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in PHOTO_SUFFIXES)


RTK_FIXED = 50


def read_photo(path: str | Path) -> Photo:
    path = Path(path)
    with Image.open(path) as im:
        width, height = im.size
        exif = im.getexif()
        detail = exif.get_ifd(_IFD_EXIF)
        gps = exif.get_ifd(_IFD_GPS)
    photo = Photo(str(path.resolve()), width=width, height=height)
    photo.camera = " ".join(
        str(exif.get(tag, "")).strip("\0 ") for tag in (0x010F, 0x0110)
    ).strip()
    photo.timestamp = str(detail.get(0x9003, "") or exif.get(0x0132, ""))
    if detail.get(0x920A):
        photo.focal_mm = float(detail[0x920A])
    camera_serial = str(detail.get(0xA431) or "").strip("\0 ")
    photo.serial = f"camera {camera_serial}" if camera_serial else ""
    if detail.get(0xA405):
        photo.focal_35 = float(detail[0xA405])
    photo.lat = _degrees(gps.get(2), gps.get(1), "S")
    photo.lon = _degrees(gps.get(4), gps.get(3), "W")
    if gps.get(6) is not None:
        below = gps.get(5) in (1, b"\x01")
        photo.alt = -float(gps[6]) if below else float(gps[6])
    _apply_dji_xmp(photo, path)
    if photo.lat == 0 and photo.lon == 0:  # written by aircraft with no GPS fix
        photo.lat = photo.lon = photo.alt = None
    return photo


def _degrees(value, ref, negative: str) -> float | None:
    if not value or len(value) != 3:
        return None
    try:
        d, m, s = (float(v) for v in value)
    except ZeroDivisionError:
        return None
    deg = d + m / 60 + s / 3600
    if isinstance(ref, bytes):
        ref = ref.decode("ascii", "ignore")
    return -deg if str(ref or "").strip("\0 ").upper() == negative else deg


def _apply_dji_xmp(photo: Photo, path: Path) -> None:
    with open(path, "rb") as f:
        head = f.read(_XMP_LIMIT)
    start = head.find(b"<x:xmpmeta")
    end = head.find(b"</x:xmpmeta>", start)
    if start < 0 or end < 0:
        return
    xmp = head[start:end].decode("utf-8", "ignore")

    def number(tag: str) -> float | None:
        m = re.search(rf"drone-dji:{tag}(?:=\"|>)\s*([+-]?[0-9.]+)", xmp)
        return float(m.group(1)) if m else None

    for attr, tag in (("yaw", "GimbalYawDegree"), ("pitch", "GimbalPitchDegree"),
                      ("roll", "GimbalRollDegree")):
        setattr(photo, attr, number(tag))
    # DJI writes these more precisely than the EXIF fields.
    lat, lon, alt = number("GpsLatitude"), number("GpsLongitude"), number("AbsoluteAltitude")
    if lat and lon:
        photo.lat, photo.lon = lat, lon
    if alt is not None:
        photo.alt = alt
    photo.rel_alt = number("RelativeAltitude")
    for kind, tag in (("camera", "CameraSerialNumber"), ("drone", "DroneSerialNumber")):
        m = re.search(rf"drone-dji:{tag}(?:=\"|>)\s*([^\"<\s]+)", xmp)
        if m and not photo.serial:
            photo.serial = f"{kind} {m.group(1)}"
    flag = number("RtkFlag")
    if flag is not None:
        photo.rtk_flag = int(flag)
    std_lon, std_lat, std_h = number("RtkStdLon"), number("RtkStdLat"), number("RtkStdHgt")
    if std_lon and std_lat and std_h:
        photo.acc_h = max(std_lon, std_lat)
        photo.acc_v = std_h


def unfixed(photos) -> list:
    """Photos that record taking their position without an RTK fix.

    Projects made before the flag was kept have it read from the files here. A position
    that came from elsewhere is never judged by the photo file's flag."""
    for p in photos:
        if (not p.source and p.rtk_flag is None and p.acc_h is not None
                and Path(p.path).is_file()):
            read = Photo(p.path)
            _apply_dji_xmp(read, Path(p.path))
            p.rtk_flag = read.rtk_flag
    return [p for p in photos if p.rtk_flag not in (None, RTK_FIXED)]


def missing(photos) -> list:
    return [p for p in photos if not Path(p.path).is_file()]


def relink(photos, points, folder: str | Path) -> tuple[int, int]:
    """Point missing photos at files of the same name under `folder`.

    Returns (found, still missing). A name found in several places is only
    taken from the one whose parent folder matches the old one.
    """
    lost = missing(photos)
    wanted = {Path(p.path).name.lower() for p in lost}
    there: dict[str, list[Path]] = {}
    for path in Path(folder).rglob("*"):
        if path.name.lower() in wanted and path.is_file():
            there.setdefault(path.name.lower(), []).append(path.resolve())
    moved = {}
    for photo in lost:
        old = Path(photo.path)
        found = there.get(old.name.lower(), [])
        if len(found) > 1:
            found = [f for f in found if f.parent.name.lower() == old.parent.name.lower()]
        if len(found) == 1:
            moved[photo.path] = photo.path = str(found[0])
    for point in points:
        point.marks = {moved.get(k, k): v for k, v in point.marks.items()}
        point.auto = [moved.get(k, k) for k in point.auto]
        point.compare = {moved.get(k, k): v for k, v in point.compare.items()}
    return len(moved), len(lost) - len(moved)
