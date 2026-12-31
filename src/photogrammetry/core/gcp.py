"""Survey point file import and export."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

from .project import GroundPoint, Project

ORDERS = {
    "PNEZD (point, northing, easting, elevation, description)": ("name", "n", "e", "z", "description"),
    "PENZD (point, easting, northing, elevation, description)": ("name", "e", "n", "z", "description"),
}
DEFAULT_ORDER = next(iter(ORDERS))

_HEADERS = {
    "name": {"name", "point", "p", "id", "pt", "label", "point name", "point number", "number"},
    "e": {"e", "x", "east", "easting"},
    "n": {"n", "y", "north", "northing"},
    "z": {"z", "elev", "elevation", "height", "h"},
    "description": {"d", "desc", "description", "code", "raw description"},
}


def read_rows(path: str | Path) -> list[list[str]]:
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    lines = [x for x in text.splitlines() if x.strip() and not x.lstrip().startswith("#")]
    if not lines:
        return []
    delimiter = max((",", "\t", ";"), key=lines[0].count)
    if lines[0].count(delimiter) == 0:
        return [x.split(None, 4) for x in lines]
    return [[c.strip() for c in row] for row in csv.reader(lines, delimiter=delimiter)]


def header_order(row: list[str]) -> tuple[str, ...] | None:
    """Column meaning taken from a header row, or None if this isn't one."""
    found = []
    for cell in row:
        key = cell.strip().lower()
        found.append(next((f for f, names in _HEADERS.items() if key in names), ""))
    return tuple(found) if {"name", "e", "n", "z"} <= set(found) else None


def parse(rows: list[list[str]], order: tuple[str, ...]) -> tuple[list[GroundPoint], list[str]]:
    """Points plus a message for every row that couldn't be read."""
    points, problems, seen = [], [], set()
    header = header_order(rows[0]) if rows else None
    if header:
        order, rows = header, rows[1:]
    for i, row in enumerate(rows, start=2 if header else 1):
        values = dict(zip(order, row))
        try:
            e, n, z = (float(values[key]) for key in ("e", "n", "z"))
            if not all(map(math.isfinite, (e, n, z))):
                raise ValueError("not a finite number")
            p = GroundPoint(values["name"], e, n, z, description=values.get("description", ""))
        except (KeyError, ValueError):
            problems.append(f"Row {i}: couldn't read coordinates from {', '.join(row)}")
            continue
        if p.name in seen:
            problems.append(f"Row {i}: duplicate point name {p.name}")
            continue
        seen.add(p.name)
        points.append(p)
    return points, problems


def export_pnezd(project: Project, path: str | Path) -> None:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    d = project.crs.decimals
    for p in project.points:
        writer.writerow([p.name, f"{p.n:.{d}f}", f"{p.e:.{d}f}", f"{p.z:.{d}f}", p.description])
    Path(path).write_text(out.getvalue(), encoding="utf-8")


def _folder_and_name(path: str) -> str:
    return "/".join(path.replace("\\", "/").split("/")[-2:]).lower()


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def export_marks(project, path) -> int:
    """Every photo mark, one line each, with no header. Returns how many.

    Each line is photo, point, x, y, click accuracy (px), photo folder. An automatic
    mark has a seventh value, "auto", so it can still be told apart on the way back."""
    rows = []
    for p in project.points:
        for photo, (x, y) in p.marks.items():
            file = Path(photo)
            rows.append([file.name, p.name, f"{x:.4f}", f"{y:.4f}", "3.0000",
                         file.parent.as_posix()] + (["auto"] if photo in p.auto else []))
    rows.sort(key=lambda r: (r[0].lower(), r[1]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    return len(rows)


def import_marks(project, path) -> tuple[int, list[str]]:
    """Put the marks of a marks file on the points and photos.

    A mark already on a photo is replaced by the file's. Returns how many marks were
    put on, and the reasons others were left out."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = [[v.strip() for v in r] for r in csv.reader(f) if any(v.strip() for v in r)]
    rows = [r for r in rows if len(r) >= 4 and _number(r[2]) is not None
            and _number(r[3]) is not None]
    if not rows:
        raise ValueError("No marks were found. Each line should be: photo, point, x, y.")
    points = {p.name: p for p in project.points}
    whole = {p.path.replace("\\", "/").lower(): p for p in project.photos}
    short: dict[str, list] = {}
    for photo in project.photos:
        short.setdefault(_folder_and_name(photo.path), []).append(photo)
    named: dict[str, list] = {}
    for photo in project.photos:
        named.setdefault(Path(photo.path).name.lower(), []).append(photo)
    added, missing = 0, {"no such point": 0, "no such photo": 0, "not a usable position": 0}
    for row in rows:
        file, name, x, y = row[0], row[1], _number(row[2]), _number(row[3])
        folder = row[5] if len(row) > 5 else ""
        wanted = (f"{folder}/{file}" if folder else file).replace("\\", "/")
        point = points.get(name)
        photo = whole.get(wanted.lower())
        if photo is None:  # moved or renamed folders: fine if only one photo can be meant
            same = (short.get(_folder_and_name(wanted))
                    or named.get(Path(file).name.lower(), []))
            photo = same[0] if len(same) == 1 else None
        if point is None:
            missing["no such point"] += 1
        elif photo is None:
            missing["no such photo"] += 1
        elif not (0 <= x < (photo.width or math.inf) and 0 <= y < (photo.height or math.inf)):
            missing["not a usable position"] += 1
        else:
            point.set_mark(photo.path, [x, y])
            point.compare.pop(photo.path, None)
            if len(row) > 6 and row[6].lower() == "auto":
                point.auto.append(photo.path)
            added += 1
    return added, [f"{count} with {reason}" for reason, count in missing.items() if count]
