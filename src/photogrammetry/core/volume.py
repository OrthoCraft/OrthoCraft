"""Area and volume inside a closed outline, with heights read from the surface model."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from .project import UNITS
from .raster import Raster

BASE_EDGE, BASE_LOWEST, BASE_LEVEL = "edge", "lowest", "level"
BASES = (("Ground at the Edges", BASE_EDGE), ("Lowest Edge Point", BASE_LOWEST),
         ("Typed Elevation", BASE_LEVEL))
MOST_PIXELS = 3000  # along the longer side of the part of the surface model that is read
CSV_COLUMNS = ("Name", "Area", "Surface Area", "Perimeter", "Cut", "Fill", "Net", "Base",
               "Base Elevation", "Area Unit", "Volume Unit")


@dataclass
class Measure:
    """One outline's figures, in project units (volumes in the project's cubic unit)."""

    area: float  # flat, as on a plan
    perimeter: float
    surface: float | None = None  # up and down the slopes
    cut: float | None = None  # above the base
    fill: float | None = None  # below the base
    low: float | None = None  # elevations of the base
    high: float | None = None
    missing: float = 0.0  # share of the outline the surface model doesn't cover
    why: str = ""  # why there are no volumes

    @property
    def net(self) -> float | None:
        return None if self.cut is None else self.cut - self.fill


def flat_area(corners) -> tuple[float, float]:
    """(area, perimeter) of a closed outline of (east, north) corners."""
    at = np.asarray(corners, float)[:, :2]
    at = at - at[0]  # large coordinates would lose precision
    nxt = np.roll(at, -1, 0)
    area = abs(float((at[:, 0] * nxt[:, 1] - nxt[:, 0] * at[:, 1]).sum())) / 2
    return area, float(np.hypot(*(nxt - at).T).sum())


def _inside(corners: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Which pixels have their middle inside the outline (corners in pixels)."""
    crossings = np.zeros((rows, cols + 1), np.int32)
    for (x0, y0), (x1, y1) in zip(corners, np.roll(corners, -1, 0)):
        if y0 == y1:
            continue
        low, high = sorted((y0, y1))
        r = np.arange(max(0, math.ceil(low - 0.5)), min(rows, math.ceil(high - 0.5)))
        x = x0 + (r + 0.5 - y0) / (y1 - y0) * (x1 - x0)
        np.add.at(crossings, (r, np.ceil(x - 0.5).astype(int).clip(0, cols)), 1)
    return np.cumsum(crossings[:, :cols], axis=1) % 2 == 1


def measure(dsm: str, corners, base: str = BASE_EDGE, level: float = 0.0) -> Measure:
    """The figures for a closed outline. Without a surface model, only the flat ones."""
    area, around = flat_area(corners)
    found = Measure(area, around)
    if not dsm:
        found.why = "Make the Surface Model to get volumes."
        return found
    at = np.asarray(corners, float)[:, :2]
    raster = Raster(dsm)
    pad = 2 * raster.gt[1]
    bounds = (*(at.min(0) - pad), *(at.max(0) + pad))
    got = raster.read_values(MOST_PIXELS, bounds)
    if got is None:
        found.why = "The outline is off the Surface Model."
        return found
    z, (west, south, east, north) = got
    rows, cols = z.shape
    dx, dy = (east - west) / cols, (north - south) / rows

    def pixel(points):
        return np.c_[(points[:, 0] - west) / dx, (north - points[:, 1]) / dy]

    inside = _inside(pixel(at), rows, cols)
    known = inside & np.isfinite(z)
    if not known.any():
        found.why = "The Surface Model has no heights inside the outline."
        return found
    found.missing = 1 - known.sum() / inside.sum()

    # Heights along the outline itself, about one a pixel.
    edge = []
    for a, b in zip(at, np.roll(at, -1, 0)):
        steps = max(2, int(math.hypot(*(b - a)) / max(dx, dy)))
        edge.append(a + (b - a) * np.arange(steps)[:, None] / steps)
    edge = np.concatenate(edge)
    spot = np.floor(pixel(edge)).astype(int)
    heights = z[spot[:, 1].clip(0, rows - 1), spot[:, 0].clip(0, cols - 1)]
    edge, heights = edge[np.isfinite(heights)], heights[np.isfinite(heights)]

    r, c = np.nonzero(known)
    top = z[r, c].astype(float)
    if base == BASE_LEVEL:
        floor = np.full(len(top), float(level))
    elif len(heights) < 3:
        found.why = "The Surface Model has no heights along the outline."
        return found
    elif base == BASE_LOWEST:
        floor = np.full(len(top), float(heights.min()))
    else:  # a surface stretched across the outline from its edges
        origin = at[0]
        here = np.c_[west + (c + 0.5) * dx, north - (r + 0.5) * dy] - origin
        floor = LinearNDInterpolator(edge - origin, heights)(here)
        gap = np.isnan(floor)
        if gap.any():
            floor[gap] = NearestNDInterpolator(edge - origin, heights)(here[gap])

    cell = found.area / inside.sum()  # shares the exact area among the pixels
    rise = top - floor
    found.cut = float(rise[rise > 0].sum() * cell)
    found.fill = float(-rise[rise < 0].sum() * cell)
    found.low, found.high = float(floor.min()), float(floor.max())

    # Slopes over 10 cm or more, so the roughness of single pixels doesn't add area.
    step = max(1, round(0.1 / UNITS[_unit(raster)] / dx)) if _unit(raster) else 1
    coarse = z[::step, ::step].astype(float)
    if min(coarse.shape) >= 2:
        down, across = np.gradient(coarse, dy * step, dx * step)
        steep = np.sqrt(1 + down ** 2 + across ** 2)[inside[::step, ::step]]
        steep = steep[np.isfinite(steep)]
        if steep.size:
            found.surface = float(found.area * steep.mean())
    return found


def _unit(raster: Raster) -> str | None:
    srs = raster._ds.GetSpatialRef()
    if srs is None:
        return None
    metres = srs.GetLinearUnits()
    return next((name for name, size in UNITS.items() if math.isclose(size, metres, rel_tol=1e-9)),
                None)


def units(unit: str) -> tuple[str, float, str, str, float]:
    """(area unit, its size, large area unit, volume unit, its size), sizes in project units."""
    if unit == "m":
        return "m²", 1.0, "ha", "m³", 1.0
    return "sq ft", 1.0, "acres", "yd³", 27.0


def large_area(area: float, unit: str) -> float:
    return area / (10_000.0 if unit == "m" else 43_560.0)


def export_csv(path, rows: list[tuple[str, str, Measure]], unit: str) -> None:
    """rows are (name, base title, figures)."""
    area_unit, area_size, _, volume_unit, volume_size = units(unit)

    def said(value, size=1.0):
        return "" if value is None else f"{value / size:.2f}"

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for name, base, m in rows:
            level = said(m.low) if m.low == m.high else f"{said(m.low)} to {said(m.high)}"
            writer.writerow([name, said(m.area, area_size), said(m.surface, area_size),
                             said(m.perimeter), said(m.cut, volume_size), said(m.fill, volume_size),
                             said(m.net, volume_size), base, level, area_unit, volume_unit])
