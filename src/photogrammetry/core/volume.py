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
STRIP = 1024  # rows of the surface model worked on at a time
CSV_COLUMNS = ("Name", "Area", "Surface Area", "Perimeter", "Cut", "Fill", "Net", "Base",
               "Base Elevation", "Area Unit", "Volume Unit", "Not Covered %")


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
    """The figures for a closed outline. Without a surface model, only the flat ones.

    Every pixel is read, a strip at a time, so a large outline loses no detail."""
    area, around = flat_area(corners)
    found = Measure(area, around)
    if not dsm:
        found.why = "Make the Surface Model to get volumes."
        return found
    raster = Raster(dsm)
    west, dx, _, north, _, step_y = raster.gt
    dy = -step_y
    corners = np.asarray(corners, float)[:, :2]
    at = np.c_[(corners[:, 0] - west) / dx, (north - corners[:, 1]) / dy]  # in pixels
    # The outline's own rows and columns, even where it runs off the surface model.
    col0, row0 = (int(v) for v in np.floor(at.min(0)) - 1)
    col1, row1 = (int(v) for v in np.ceil(at.max(0)) + 1)
    if col1 <= 0 or row1 <= 0 or col0 >= raster.width or row0 >= raster.height:
        found.why = "The outline is off the Surface Model."
        return found
    cols = col1 - col0
    at = at - (col0, row0)

    # Heights along the outline itself, one a pixel.
    edge = []
    for a, b in zip(at, np.roll(at, -1, 0)):
        steps = max(2, int(math.hypot(*(b - a))))
        edge.append(a + (b - a) * np.arange(steps)[:, None] / steps)
    edge = np.concatenate(edge)
    spot = np.floor(edge).astype(int)
    heights = np.full(len(edge), np.nan)
    for top in range(0, row1 - row0, STRIP):
        here = (spot[:, 1] >= top) & (spot[:, 1] < top + STRIP)
        if here.any():
            z = _read(raster, col0, row0 + top, cols, STRIP)
            heights[here] = z[spot[here, 1] - top, spot[here, 0].clip(0, cols - 1)]
    edge, heights = edge[np.isfinite(heights)], heights[np.isfinite(heights)]

    surface = None
    if base == BASE_EDGE and len(heights) >= 3:  # stretched across the outline from its edges
        flat = edge * (dx, dy)
        surface = LinearNDInterpolator(flat, heights), NearestNDInterpolator(flat, heights)
    no_edges = base != BASE_LEVEL and len(heights) < 3

    # Slopes over 10 cm or more, so the roughness of single pixels doesn't add area.
    unit = _unit(raster)
    skip = max(1, round(0.1 / UNITS[unit] / dx)) if unit else 1
    tall = max(STRIP // skip, 1) * skip

    inside_count = known_count = steep_count = 0
    cut = fill = steep_sum = 0.0
    low, high = math.inf, -math.inf
    for top in range(0, row1 - row0, tall):
        rows = min(tall, row1 - row0 - top)
        inside = _inside(at - (0, top), rows, cols)
        if not inside.any():
            continue
        # A little of the strips above and below, for the slopes along the joins.
        above = skip if top else 0
        z = _read(raster, col0, row0 + top - above, cols, rows + above + skip)
        coarse = z[::skip, ::skip]
        if min(coarse.shape) >= 2:
            down, across = np.gradient(coarse.astype(float), dy * skip, dx * skip)
            own = slice(above // skip, above // skip + len(range(0, rows, skip)))
            steep = np.sqrt(1 + down[own] ** 2 + across[own] ** 2)[inside[::skip, ::skip]]
            steep = steep[np.isfinite(steep)]
            steep_sum, steep_count = steep_sum + float(steep.sum()), steep_count + steep.size
        z = z[above:above + rows]
        known = inside & np.isfinite(z)
        inside_count += int(inside.sum())
        r, c = np.nonzero(known)
        known_count += len(r)
        if not len(r) or no_edges:
            continue
        ground = z[r, c].astype(float)
        if base == BASE_LEVEL:
            floor = np.full(len(r), float(level))
        elif base == BASE_LOWEST:
            floor = np.full(len(r), float(heights.min()))
        else:
            here = np.c_[(c + 0.5) * dx, (r + top + 0.5) * dy]
            floor = surface[0](here)
            gap = np.isnan(floor)
            if gap.any():
                floor[gap] = surface[1](here[gap])
        rise = ground - floor
        cut += float(rise[rise > 0].sum())
        fill -= float(rise[rise < 0].sum())
        low, high = min(low, float(floor.min())), max(high, float(floor.max()))

    if not known_count:
        found.why = "The Surface Model has no heights inside the outline."
        return found
    found.missing = 1 - known_count / inside_count
    if no_edges:
        found.why = "The Surface Model has no heights along the outline."
        return found
    cell = found.area / inside_count  # shares the exact area among the pixels
    found.cut, found.fill, found.low, found.high = cut * cell, fill * cell, low, high
    if steep_count:
        found.surface = found.area * steep_sum / steep_count
    return found


def _read(raster: Raster, col: int, row: int, cols: int, rows: int) -> np.ndarray:
    """Heights of a block of pixels, NaN where there are none, off the model included."""
    out = np.full((rows, cols), np.nan, np.float32)
    x0, y0 = max(col, 0), max(row, 0)
    x1, y1 = min(col + cols, raster.width), min(row + rows, raster.height)
    if x1 > x0 and y1 > y0:
        out[y0 - row:y1 - row, x0 - col:x1 - col] = raster.read_block(x0, y0, x1 - x0, y1 - y0)
    return out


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
                             said(m.net, volume_size), base, level, area_unit, volume_unit,
                             "" if m.cut is None else f"{m.missing:.1%}".rstrip("%")])
