"""Survey point file import and export."""

from __future__ import annotations

import csv
import io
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
            p = GroundPoint(values["name"], float(values["e"]), float(values["n"]),
                            float(values["z"]), description=values.get("description", ""))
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
