"""The DTM (bare ground) made from the dense cloud's ground class."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
from osgeo import gdal
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from . import breaklines, classes, densereport, georef
from .area import Area
from .project import UNITS, Project

gdal.UseExceptions()

EMPTY = -9999.0
MOST_CELLS = 60_000_000
BRIDGED = 1.0  # metres: gaps always filled from their edges
INSIDE = 3.0  # metres: breaks in the site's outline closed before filling holes
BESIDE = 1.5  # feet each side of a breakline where the surface is rebuilt to it
ACROSS = 30.0  # feet from a breakline to which its side of a hole is filled from that side
OVER = 1.0  # metres: a surface model this far off a line is a roof or a tree, and is left
TILE = 2048  # cells


def current(products) -> str:
    """The DTM to show: the newest of the one made from the ground class and the one the
    Orthomosaic step wrote beside the surface model. "" when there is none for this cloud."""
    found = []
    cloud = Path(products.dense) if products.dense else None
    if products.dem and Path(products.dem).exists():
        made = Path(products.dem).stat().st_mtime
        if not (cloud and cloud.exists() and made < cloud.stat().st_mtime - 60):
            found.append((made, products.dem))
    if products.dsm and Path(products.dsm).exists():
        surface = Path(products.dsm)
        ground = surface.with_name("dtm.tif")
        # one left from an earlier run is older than the surface model beside it
        if ground.exists() and ground.stat().st_mtime >= surface.stat().st_mtime - 60:
            found.append((ground.stat().st_mtime, str(ground)))
    return max(found)[1] if found else ""


def follow(z: np.ndarray, west: float, north: float, cell: float, lines: list,
           unit: str, most: float | None = None) -> None:
    """Make a north-up grid (NaN where empty, project units) keep to the breaklines, in place.

    Beside each line the cells are rebuilt from triangles that run from the line out to the
    surface a little way off, so the line's heights and its edge come through. Empty cells
    stay empty. most: cells that would move further than this are left as they are."""
    if not lines:
        return
    foot = 0.3048 / UNITS[unit]
    rows, columns = z.shape
    have = np.isfinite(z)
    if not have.any():
        return

    def cell_of(xy):
        return (np.floor((north - xy[:, 1]) / cell).astype(np.int64),
                np.floor((xy[:, 0] - west) / cell).astype(np.int64))

    def height(xy):
        row, column = cell_of(xy)
        row, column = row.clip(0, rows - 1), column.clip(0, columns - 1)
        return np.where(have[row, column], z[row, column], np.nanmedian(z[::8, ::8]))

    # a wall's two lines must not touch or cross seen from above
    lines = breaklines.held_apart(lines, height, foot)
    if not lines:
        return
    on_line = np.vstack([breaklines._dense(run, cell / 2) for _, run in lines])
    clear = max(BESIDE * foot, 3 * cell)
    reach = int(np.ceil(clear / cell)) + 4
    row, column = cell_of(on_line)
    inside = (row >= 0) & (row < rows) & (column >= 0) & (column < columns)
    if not inside.any():
        return
    # worked a tile at a time, and only where a line passes: a 3 cm surface model is large
    row, column = row[inside], column[inside]
    free_rows, free_columns = row // TILE, column // TILE
    around, band = [], []
    tiles = {(a + i, b + j) for a, b in set(zip(free_rows.tolist(), free_columns.tolist()))
             for i in (-1, 0, 1) for j in (-1, 0, 1)}
    for a, b in sorted(tiles):
        top, left = a * TILE, b * TILE
        if top >= rows or left >= columns or a < 0 or b < 0:
            continue
        low, side = max(top - reach, 0), max(left - reach, 0)
        high, far = min(top + TILE + reach, rows), min(left + TILE + reach, columns)
        near = (row >= low) & (row < high) & (column >= side) & (column < far)
        if not near.any():
            continue
        free = np.ones((high - low, far - side), bool)
        free[row[near] - low, column[near] - side] = False
        away = ndimage.distance_transform_edt(free) * cell
        # the tile itself, without the margin it was measured with
        away = away[top - low:top - low + TILE, left - side:left - side + TILE]
        known = have[top:top + TILE, left:left + TILE]
        for found, wanted in ((around, (away > clear) & (away <= clear + 3 * cell)),
                              (band, away <= clear)):
            r, c = np.nonzero(known & wanted)
            found.append(np.column_stack([r + top, c + left]))
    around, band = np.vstack(around), np.vstack(band)
    # measured from the grid's corner, so large map coordinates lose nothing
    points = np.vstack([
        np.column_stack([(around[:, 1] + 0.5) * cell, -(around[:, 0] + 0.5) * cell,
                         z[around[:, 0], around[:, 1]]]),
        on_line - [west, north, 0.0]])
    surface = LinearNDInterpolator(points[:, :2], points[:, 2])
    for i in range(0, len(band), 1_000_000):
        r, c = band[i:i + 1_000_000].T
        new = surface((c + 0.5) * cell, -(r + 0.5) * cell)
        good = np.isfinite(new)
        if most is not None:
            good[good] = np.abs(new[good] - z[r[good], c[good]]) <= most
        z[r[good], c[good]] = new[good]


def fill_to_lines(z: np.ndarray, have: np.ndarray, west: float, north: float, cell: float,
                  lines: list, unit: str) -> None:
    """Fill again, in place, the holes a breakline runs through or beside.

    Filling from all round a hole takes heights from across a wall or bank and raises a mound
    below it. Here each side is filled from its own edge of the hole to the line."""
    if not lines:
        return
    foot = 0.3048 / UNITS[unit]
    rows, columns = z.shape

    def height(xy):
        row = np.floor((north - xy[:, 1]) / cell).astype(np.int64).clip(0, rows - 1)
        column = np.floor((xy[:, 0] - west) / cell).astype(np.int64).clip(0, columns - 1)
        found = z[row, column]  # the first filling too: a hole is often below a wall
        return np.where(np.isfinite(found), found, np.nanmedian(z[::8, ::8]))

    lines = breaklines.held_apart(lines, height, foot)
    if not lines:
        return
    on_line = np.vstack([breaklines._dense(run, cell / 2) for _, run in lines])
    row = np.floor((north - on_line[:, 1]) / cell).astype(np.int64)
    column = np.floor((on_line[:, 0] - west) / cell).astype(np.int64)
    inside = (row >= 0) & (row < rows) & (column >= 0) & (column < columns)
    row, column = row[inside], column[inside]
    clear = max(int(np.ceil(BESIDE * foot / cell)), 3)
    near_line = np.zeros(z.shape, bool)
    near_line[row, column] = True
    # as for Export Surface, ground right beside a line is not trusted: at a wall some of it
    # is the top's, seen past the bottom line
    reach = max(int(round(breaklines.CLEAR * foot / cell)), clear)
    if len(row):
        around = (slice(max(row.min() - reach, 0), row.max() + reach + 1),
                  slice(max(column.min() - reach, 0), column.max() + reach + 1))
        beside = ndimage.binary_dilation(near_line[around], iterations=reach)
        have = have.copy()
        have[around] &= ~beside
        # further out still, below a wall, ground standing over half its height is the top's
        on = on_line[inside]
        xy = on[:, :2] - [west, north]
        tree = cKDTree(xy)
        top = np.array([on[near, 2].max() for near in
                        tree.query_ball_point(xy, breaklines.CLEAR * foot)])
        far = int(np.ceil(breaklines.WALL / 2 * foot / cell))
        around = (slice(max(row.min() - far, 0), row.max() + far + 1),
                  slice(max(column.min() - far, 0), column.max() + far + 1))
        r, c = np.nonzero(have[around])
        r, c = r + around[0].start, c + around[1].start
        apart, n = tree.query(np.column_stack([(c + 0.5) * cell, -(r + 0.5) * cell]),
                              distance_upper_bound=breaklines.WALL / 2 * foot)
        found = np.isfinite(apart)
        r, c, n = r[found], c[found], n[found]
        stray = (top[n] - on[n, 2] >= breaklines.STEP * foot) & (z[r, c] > (top[n] + on[n, 2]) / 2)
        have[r[stray], c[stray]] = False
    holes, _ = ndimage.label(np.isfinite(z) & ~have, np.ones((3, 3)))
    # the holes that come within reach of a line
    spread = np.arange(-clear, clear + 1)
    touched = np.unique(np.concatenate(
        [holes[(row + i).clip(0, rows - 1), (column + j).clip(0, columns - 1)]
         for i in spread for j in spread] or [np.empty(0, np.int32)]))
    slices = ndimage.find_objects(holes)
    for number in touched[touched > 0]:
        box = tuple(slice(max(s.start - clear - 2, 0), s.stop + clear + 2)
                    for s in slices[number - 1])
        hole = holes[box] == number
        edge = ndimage.binary_dilation(hole, iterations=2) & have[box]
        r, c = np.nonzero(edge)
        r, c = r + box[0].start, c + box[1].start
        points = np.vstack([
            np.column_stack([(c + 0.5) * cell, -(r + 0.5) * cell, z[r, c]]),
            on_line - [west, north, 0.0]])
        surface = LinearNDInterpolator(points[:, :2], points[:, 2])
        r, c = np.nonzero(hole)
        r, c = r + box[0].start, c + box[1].start
        new = surface((c + 0.5) * cell, -(r + 0.5) * cell)
        # near the lines only: a hole that runs a long way from them is left as it was there
        away = ndimage.distance_transform_edt(~near_line[box])[r - box[0].start,
                                                               c - box[1].start] * cell
        share = np.clip((2 * ACROSS * foot - away) / (ACROSS * foot), 0, 1)
        good = np.isfinite(new) & (share > 0)
        r, c, share = r[good], c[good], share[good]
        z[r, c] += (new[good] - z[r, c]) * share


def trim(z: np.ndarray, west: float, north: float, cell: float, project: Project) -> None:
    """Empty the cells outside the drawn area, in place."""
    low = np.array([west, north - z.shape[0] * cell, 0.0])
    area = Area.of(project, low, margin=0.0)
    if area is None:
        return
    metres = UNITS[project.crs.unit]
    x = (np.arange(z.shape[1]) + 0.5) * cell * metres
    for row in range(z.shape[0]):
        y = (z.shape[0] - row - 0.5) * cell * metres
        z[row, ~area.contains(np.column_stack([x, np.full(len(x), y)]))] = np.nan


def make(project: Project, cell_cm: float, fill: bool, progress=lambda f, m: None) -> Path:
    """Write dtm.tif beside the dense cloud. cell_cm: the cell size. fill: carry the ground
    across holes left by buildings, cars and trees; otherwise they stay empty."""
    cloud = densereport.cloud_of(project)
    if cloud is None:
        raise ValueError("Make the dense point cloud first.")
    found = classes.load(project)
    if found is None:
        raise ValueError("The dense cloud has no ground class yet. Classify it in the 3D View, "
                         "on the Dense Cloud tab, then try again.")
    metres = UNITS[project.crs.unit]
    cell = cell_cm / 100 / metres
    with laspy.open(cloud) as reader:
        low, high = reader.header.mins, reader.header.maxs
        columns = max(int(np.ceil((high[0] - low[0]) / cell)), 1)
        rows = max(int(np.ceil((high[1] - low[1]) / cell)), 1)
        if columns * rows > MOST_CELLS:
            least = cell_cm * np.sqrt(columns * rows / MOST_CELLS)
            raise ValueError(f"This site is too large for {cell_cm:g} cm cells. "
                             f"Use {np.ceil(least):g} cm or more.")
        west, north = low[0], low[1] + rows * cell
        total, count = np.zeros(rows * columns), np.zeros(rows * columns, np.int32)
        done = 0
        for chunk in reader.chunk_iterator(4_000_000):
            ground = found[0][done:done + len(chunk)] == classes.GROUND
            done += len(chunk)
            column = ((np.asarray(chunk.x)[ground] - west) / cell).astype(np.int64)
            row = ((north - np.asarray(chunk.y)[ground]) / cell).astype(np.int64)
            at = np.clip(row, 0, rows - 1) * columns + np.clip(column, 0, columns - 1)
            np.add.at(total, at, np.asarray(chunk.z)[ground] - low[2])
            np.add.at(count, at, 1)
            progress(0.6 * done / reader.header.point_count, "Reading the ground points")
    have = count.reshape(rows, columns) > 0
    if not have.any():
        raise ValueError("No points are classed as ground.")
    z = np.full(have.shape, EMPTY, np.float32)
    z[have] = total.reshape(have.shape)[have] / count.reshape(have.shape)[have] + low[2]
    del total, count

    progress(0.65, "Filling gaps")
    reach = max(int(round((INSIDE if fill else BRIDGED / 2) / (cell * metres))), 1)
    padded = np.pad(have, reach + 1)
    grown = ndimage.distance_transform_edt(~padded) <= reach
    if fill:
        grown = ndimage.binary_fill_holes(grown)
    wanted = (ndimage.distance_transform_edt(grown) > reach)[reach + 1:-reach - 1,
                                                              reach + 1:-reach - 1]
    wanted |= have
    del padded, grown

    grid = gdal.GetDriverByName("MEM").Create("", columns, rows, 1, gdal.GDT_Float32)
    band = grid.GetRasterBand(1)
    band.SetNoDataValue(EMPTY)
    band.WriteArray(z)
    progress(0.75, "Filling gaps")
    stopped = []

    def step(done, *_):
        # GDAL swallows what a callback raises, so a Cancel is kept and raised after it
        try:
            progress(0.75 + 0.07 * done, "Filling gaps")
        except BaseException as exc:
            stopped.append(exc)
            return 0
        return 1

    try:
        gdal.FillNodata(band, None, float(np.hypot(rows, columns)), 2, callback=step)
    except RuntimeError:
        if not stopped:
            raise
    if stopped:
        raise stopped[0]
    z = np.where(wanted, band.ReadAsArray(), EMPTY).astype(np.float32)

    z[z == EMPTY] = np.nan
    lines = breaklines.lines_of(project)[0]
    if lines:
        progress(0.82, "Following the breaklines")
        fill_to_lines(z, have, west, north, cell, lines, project.crs.unit)
        progress(0.86, "Following the breaklines")
        follow(z, west, north, cell, lines, project.crs.unit)
    progress(0.88, "Trimming to the area")
    trim(z, west, north, cell, project)
    if not np.isfinite(z).any():
        raise ValueError("The drawn area has no ground in it. Check the outline on the AREA "
                         "layer.")
    z[np.isnan(z)] = EMPTY

    progress(0.9, "Saving the DTM")
    path = cloud.with_name("dtm.tif")
    made = cloud.with_name("dem.new.tif")  # a failed write leaves the last one whole
    out = gdal.GetDriverByName("GTiff").Create(str(made), columns, rows, 1, gdal.GDT_Float32,
                                               ["TILED=YES", "COMPRESS=DEFLATE"])
    out.SetGeoTransform((west, cell, 0, north, 0, -cell))
    out.SetProjection(georef.wkt(project.crs))
    out.GetRasterBand(1).SetNoDataValue(EMPTY)
    out.GetRasterBand(1).WriteArray(z)
    out = None
    made.replace(path)
    path.with_suffix(".tfw").write_text(
        f"{cell!r}\n0\n0\n{-cell!r}\n{west + cell / 2!r}\n{north - cell / 2!r}\n")
    return path
