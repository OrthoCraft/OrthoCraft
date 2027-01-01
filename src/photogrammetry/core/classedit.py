"""Changing classes by hand: which points a drawn outline takes in, keeping the change, and
the ground grid that contours are drawn from.

"Points" here are the viewer's, arranged in tiles (see core.pointlod). Model.order says where
each one sits in the cloud file, which is the order the classes are saved in.
"""

from __future__ import annotations

import copy
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator

from . import breaklines, classes, pointlod
from .project import UNITS

CELL = 0.15  # metres: the ground grid under the contours
MOST_CELLS = 25_000_000  # a very large site gets bigger cells than that
AREA_STEP = 0.3  # metres: the spacing of the points an interpolated area may be saved as
SMOOTH = 2.0  # cells: how far heights are evened out before contouring
KEPT = 0.015  # metres: the most that may move the ground, so ditches keep their depth
CHUNK = 4_000_000
PIECE = 200.0  # square metres: a separate patch of surface smaller than this is left out
EDGE = 3.0  # metres: notches in the surface's outline narrower than twice this are closed


def select(xyz: np.ndarray, tiles: pointlod.Tiles, cls: np.ndarray, matrix: np.ndarray,
           size: tuple[int, int], outline, hidden=()) -> np.ndarray:
    """Indices of the points drawn inside an outline on screen, at any depth.

    matrix takes a point to clip space, size is the view's (width, height) and outline is
    [(x, y), ...] with y downward. Points of a class that is turned off are left alone.
    """
    width, height = size
    mask = _inside(width, height, outline)
    if not mask.any():
        return np.empty(0, np.int64)
    rows, columns = np.nonzero(mask)
    box = columns.min(), columns.max(), rows.min(), rows.max()
    seen = np.ones(256, bool)
    seen[list(hidden)] = False
    m = np.asarray(matrix, np.float32)

    def screen(points):
        clip = points @ m[:, :3].T + m[:, 3]
        w = clip[:, 3]
        ahead = w > 1e-6
        safe = np.where(ahead, w, 1.0)
        return ((clip[:, 0] / safe + 1) / 2 * width, (1 - clip[:, 1] / safe) / 2 * height, ahead)

    def one(i: int):
        first, last = int(tiles.start[i]), int(tiles.start[i + 1])
        low, high = tiles.low[i], tiles.high[i]
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                            for z in (low[2], high[2])], np.float32)
        x, y, ahead = screen(corners)
        if ahead.all() and (x.max() < box[0] or x.min() > box[1] + 1
                            or y.max() < box[2] or y.min() > box[3] + 1):
            return None  # nowhere near
        x, y, ahead = screen(np.asarray(xyz[first:last], np.float32))
        near = ahead & (x >= 0) & (x < width) & (y >= 0) & (y < height) & seen[cls[first:last]]
        at = np.flatnonzero(near)
        at = at[mask[y[at].astype(np.intp), x[at].astype(np.intp)] > 0]
        return at + first

    with ThreadPoolExecutor(pointlod._workers()) as pool:
        found = [f for f in pool.map(one, range(len(tiles))) if f is not None and len(f)]
    return np.concatenate(found) if found else np.empty(0, np.int64)


def _inside(width: int, height: int, outline) -> np.ndarray:
    """1 for every pixel of the view inside the outline."""
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in [*outline, outline[0]]:
        ring.AddPoint_2D(float(x), float(y))
    shape = ogr.Geometry(ogr.wkbPolygon)
    shape.AddGeometry(ring)
    if not shape.IsValid():
        shape = shape.MakeValid()  # a drawn outline may cross itself
    store = ogr.GetDriverByName("MEM").CreateDataSource("outline")
    layer = store.CreateLayer("outline")
    made = ogr.Feature(layer.GetLayerDefn())
    made.SetGeometry(shape)
    layer.CreateFeature(made)
    raster = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
    raster.SetGeoTransform((0, 1, 0, 0, 0, 1))  # its rows run down, as the screen's do
    gdal.RasterizeLayer(raster, [1], layer, burn_values=[1])
    return raster.ReadAsArray()


class Edits:
    """Classes changed by hand in one loaded cloud, with undo, saved beside the cloud.

    model needs cls and order; cloud is the file the classes belong to. The first change
    keeps a copy of the automatic classes as dense_classes_auto.npz.
    """

    def __init__(self, model, cloud: Path):
        self.model, self.cloud = model, Path(cloud)
        self.undone: list = []
        self.done: list = []  # (indices, classes before, class after)
        self._saved = None  # what the classes file holds
        self._lock = threading.Lock()
        self._wanted = False
        self._writer: threading.Thread | None = None

    def set(self, index: np.ndarray, code: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Give these points a class. Returns (indices, before, after) of those that changed."""
        index = index[self.model.cls[index] != code]
        before = self.model.cls[index].copy()
        if len(index):
            self.done.append((index, before, code))
            self.undone.clear()
            self._write(index, code)
        return index, before, np.full(len(index), code, np.uint8)

    def undo(self):
        if not self.done:
            return None
        index, before, code = self.done.pop()
        self.undone.append((index, before, code))
        self._write(index, before)
        return index, np.full(len(index), code, np.uint8), before

    def redo(self):
        if not self.undone:
            return None
        index, before, code = self.undone.pop()
        self.done.append((index, before, code))
        self._write(index, code)
        return index, before, np.full(len(index), code, np.uint8)

    def _load(self) -> None:
        path = classes.file_of(self.cloud)
        with np.load(path) as held:
            saved = {k: held[k] for k in held.files}
        if str(saved["stamp"]) != classes.stamp(self.cloud):
            raise ValueError("The cloud has changed since it was classified. Classify it again.")
        kept = path.with_name("dense_classes_auto.npz")
        stale = True
        if kept.exists():
            with np.load(kept) as held:
                stale = str(held["stamp"]) != str(saved["stamp"])
        if stale:
            shutil.copyfile(path, kept)
        self._saved = saved

    def _write(self, index: np.ndarray, value) -> None:
        if self._saved is None:
            self._load()
        self.model.cls[index] = value
        marked = classes.noise(self.cloud)
        if marked is not None and marked[self.model.order[index]].any():
            # A class given by hand takes a point out of the Edge Cleanup's strays.
            marked[self.model.order[index]] = False
            classes.save_noise(self.cloud, classes.stamp(self.cloud), marked,
                               classes.noise_level(self.cloud)[0])
        with self._lock:
            self._saved["classes"][self.model.order[index]] = value
            self._wanted = True
            if self._writer is None:
                self._writer = threading.Thread(target=self._save)
                self._writer.start()

    def _save(self) -> None:
        """Write until the file is up to date. Not a daemon, so closing the app waits."""
        path = classes.file_of(self.cloud)
        part = path.with_name(path.stem + ".tmp.npz")
        while True:
            with self._lock:
                if not self._wanted:
                    self._writer = None
                    return
                self._wanted = False
                saved = dict(self._saved, classes=self._saved["classes"].copy())
            figures = json.loads(str(saved["figures"]))
            counts = np.bincount(saved["classes"], minlength=8)
            figures["counts"] = {str(c): int(counts[c]) for c in classes.NAMES}
            figures["edited"] = True
            saved["figures"] = json.dumps(figures)
            try:
                np.savez_compressed(part, **saved)
                part.replace(path)
                self.model.saved_mtime = path.stat().st_mtime
            except OSError as exc:
                self.model.save_error = str(exc)
                part.unlink(missing_ok=True)

    def wait(self) -> None:
        writer = self._writer
        if writer is not None:
            writer.join()


class Ground:
    """Mean ground height on a grid, kept up to date as points change class."""

    def __init__(self, xyz: np.ndarray, cls: np.ndarray, unit: str):
        self.xyz, self.unit = xyz, unit
        self.filled = None  # cells to carry heights across, whatever is in them
        self.cell = CELL / UNITS[unit]
        low, high = np.full(2, np.inf), np.full(2, -np.inf)
        for i in range(0, len(xyz), CHUNK):
            part = xyz[i:i + CHUNK, :2]
            low, high = np.minimum(low, part.min(axis=0)), np.maximum(high, part.max(axis=0))
        self.west, self.north = float(low[0]), float(high[1])
        self.cell = max(self.cell, float(np.sqrt((high - low).prod() / MOST_CELLS)))
        self.shape = (int((high[1] - low[1]) / self.cell) + 1,
                      int((high[0] - low[0]) / self.cell) + 1)
        self.total = np.zeros(self.shape[0] * self.shape[1])
        self.count = np.zeros(len(self.total), np.int64)
        for i in range(0, len(xyz), CHUNK):
            self._add(xyz[i:i + CHUNK][cls[i:i + CHUNK] == classes.GROUND], 1)

    def _add(self, points: np.ndarray, sign: int) -> None:
        if not len(points):
            return
        column = ((points[:, 0] - self.west) / self.cell).astype(np.int64)
        row = ((self.north - points[:, 1]) / self.cell).astype(np.int64)
        at = (np.clip(row, 0, self.shape[0] - 1) * self.shape[1]
              + np.clip(column, 0, self.shape[1] - 1))
        low, high = int(at.min()), int(at.max()) + 1  # only the cells these points fall in
        at = at - low
        self.total[low:high] += sign * np.bincount(at, points[:, 2], high - low)
        self.count[low:high] += sign * np.bincount(at, minlength=high - low)

    def changed(self, index: np.ndarray, before: np.ndarray, after: np.ndarray) -> None:
        self._add(self.xyz[index[before == classes.GROUND]], -1)
        self._add(self.xyz[index[after == classes.GROUND]], 1)

    def grid(self) -> np.ndarray:
        """Smoothed heights, rows from the north, NaN where no ground was seen."""
        have = (self.count > 0).reshape(self.shape)
        if not have.any():
            return np.full(self.shape, np.nan)
        z = (self.total / np.maximum(self.count, 1)).reshape(self.shape)
        # Close narrow gaps only: under a building or a wide tree the ground stays unknown.
        steps = max(int(round(classes.BRIDGED / 2 / CELL)), 1)
        closed = ndimage.binary_erosion(ndimage.binary_dilation(have, iterations=steps),
                                        iterations=steps, border_value=1)
        nearest = ndimage.distance_transform_edt(~have, return_distances=False,
                                                 return_indices=True)
        filled = z[tuple(nearest)]
        # Evened out widely where the ground is even, but never pulled far from what was
        # measured: a wide average fills in a narrow ditch and takes its contours away.
        close = ndimage.gaussian_filter(filled, 1.0)
        limit = KEPT / UNITS[self.unit]
        smooth = close + np.clip(ndimage.gaussian_filter(filled, SMOOTH) - close, -limit, limit)
        return np.where(have | closed, smooth, np.nan)

    def _continuous(self) -> np.ndarray:
        """The ground grid for a surface: carried across buildings, cars and anything else
        inside the site, without stray patches."""
        z = self.grid()
        have = np.isfinite(z)
        if not have.any():
            return z
        reach = max(int(round(EDGE / CELL)), 1)
        wide = np.pad(have, reach)
        wide = ndimage.binary_erosion(ndimage.binary_dilation(wide, iterations=reach),
                                      iterations=reach)
        inside = ndimage.binary_fill_holes(wide)[reach:-reach, reach:-reach] | have
        if self.filled is not None:
            inside |= self.filled
        gaps = inside & ~have
        if gaps.any():
            rim = have & ndimage.binary_dilation(gaps)
            at, want = np.argwhere(rim), np.argwhere(gaps)
            if len(at) >= 3:
                fill = LinearNDInterpolator(at, z[rim])(want)
                lost = ~np.isfinite(fill)
                if lost.any():
                    _, near = ndimage.distance_transform_edt(~have, return_indices=True)
                    row, column = want[lost].T
                    fill[lost] = z[near[0][row, column], near[1][row, column]]
                z[gaps] = fill
        keep = np.isfinite(z)
        pieces, n = ndimage.label(keep)
        if n:
            size = np.bincount(pieces.ravel())
            size[0] = 0
            least = min(PIECE / CELL ** 2, size.max())  # never leave out the main one
            keep &= size[pieces] >= least
        return np.where(keep, z, np.nan)

    # Areas to interpolate across, each kept as the middles of its cells, (n, 2) east, north.

    def cells_within(self, origin, matrix: np.ndarray, size: tuple[int, int],
                     outline) -> np.ndarray:
        """The area of ground inside an outline on screen, given as select() takes it."""
        z = self.grid()
        have = np.isfinite(z)
        if not have.any():
            return np.empty((0, 2))
        z = z[tuple(ndimage.distance_transform_edt(~have, return_distances=False,
                                                   return_indices=True))]
        row, column = np.indices(self.shape).reshape(2, -1)
        east = self.west + (column + 0.5) * self.cell
        north = self.north - (row + 0.5) * self.cell
        clip = (np.column_stack([east, north, z.ravel(), np.ones(len(east))])
                @ np.asarray(matrix, float).T)
        width, height = size
        ahead = clip[:, 3] > 1e-6
        safe = np.where(ahead, clip[:, 3], 1.0)
        x, y = (clip[:, 0] / safe + 1) / 2 * width, (1 - clip[:, 1] / safe) / 2 * height
        near = np.flatnonzero(ahead & (x >= 0) & (x < width) & (y >= 0) & (y < height))
        mask = _inside(width, height, outline)
        near = near[mask[y[near].astype(np.intp), x[near].astype(np.intp)] > 0]
        return np.column_stack([east[near] + origin[0], north[near] + origin[1]])

    def _without(self, origin, areas) -> "Ground":
        """This ground with nothing measured inside the areas, to be filled from around."""
        if not areas:
            return self
        at = np.vstack(areas)
        other = copy.copy(self)
        other.filled = np.zeros(self.shape, bool)
        # Areas from before the cells were made smaller are points 0.3 m apart: each one
        # stands for the square of that size around it.
        half = AREA_STEP / 2 / UNITS[self.unit]
        across = np.arange(-half, half + 1e-9, self.cell)
        for dx in np.r_[across, half]:
            for dy in np.r_[across, half]:
                column = np.floor((at[:, 0] + dx - origin[0] - self.west) / self.cell).astype(np.int64)
                row = np.floor((self.north + origin[1] - at[:, 1] - dy) / self.cell).astype(np.int64)
                ok = (row >= 0) & (row < self.shape[0]) & (column >= 0) & (column < self.shape[1])
                other.filled[row[ok], column[ok]] = True
        other.total, other.count = self.total.copy(), self.count.copy()
        other.total[other.filled.ravel()] = 0
        other.count[other.filled.ravel()] = 0
        return other

    def surface(self, origin, spacing: float, lines=(), most: int = 2_000_000, areas=(),
                follow=()):
        """The ground as a TIN: (n, 3) east, north, height and (m, 3) corners of each triangle.

        Points are taken from the same grid as the contours, about spacing apart, so the two
        agree. Heights under buildings, cars and the like are carried across from the ground
        around. lines are breaklines from breaklines.lines_of: with them the result has a
        third value, how many pieces of line couldn't be followed.
        """
        if areas:
            return self._without(origin, areas).surface(origin, spacing, lines, most, follow=follow)
        step = max(spacing / self.cell, 1.0)
        rows, columns = (np.round(np.arange(0, n, step)).astype(np.int64).clip(0, n - 1)
                         for n in self.shape)
        if len(rows) * len(columns) > 4 * most:
            raise ValueError("That spacing makes too big a surface. Use a bigger one.")
        whole = self._continuous()
        z = whole[np.ix_(rows, columns)]
        have = np.isfinite(z)
        if lines or follow:
            r, c = np.nonzero(have)
            ground = np.column_stack([
                self.west + origin[0] + (columns[c] + 0.5) * self.cell,
                self.north + origin[1] - (rows[r] + 0.5) * self.cell,
                z[have] + origin[2]])
            site = ndimage.binary_dilation(np.isfinite(whole))

            def inside(xy):
                column = np.floor((xy[:, 0] - origin[0] - self.west) / self.cell).astype(np.int64)
                row = np.floor((self.north + origin[1] - xy[:, 1]) / self.cell).astype(np.int64)
                ok = ((row >= 0) & (row < self.shape[0])
                      & (column >= 0) & (column < self.shape[1]))
                ok[ok] = site[row[ok], column[ok]]
                return ok

            return breaklines.triangulate(ground, lines, step * self.cell, inside,
                                          0.3048 / UNITS[self.unit], follow)
        number = np.full(z.shape, -1, np.int64)
        number[have] = np.arange(have.sum())
        nw, ne = number[:-1, :-1], number[:-1, 1:]
        sw, se = number[1:, :-1], number[1:, 1:]
        faces = []
        # Two triangles to a square, anticlockwise from above; where one corner of a square
        # is missing, the other three still make one.
        for corners, only in (((nw, sw, se), None), ((nw, se, ne), None),
                              ((sw, se, ne), nw), ((nw, sw, ne), se)):
            keep = (corners[0] >= 0) & (corners[1] >= 0) & (corners[2] >= 0)
            if only is not None:
                keep &= only < 0
            faces.append(np.column_stack([c[keep] for c in corners]))
        faces = np.concatenate(faces)
        if not len(faces):
            return np.empty((0, 3)), faces
        if len(faces) > 2 * most:
            raise ValueError("That spacing makes too big a surface. Use a bigger one.")
        used = np.unique(faces)
        r, c = np.nonzero(have)
        r, c = r[used], c[used]
        points = np.column_stack([
            self.west + origin[0] + (columns[c] + 0.5) * self.cell,
            self.north + origin[1] - (rows[r] + 0.5) * self.cell,
            z[have][used] + origin[2]])
        return points, np.searchsorted(used, faces)

    def calm_surface(self, origin, spacing: float, lines=(), areas=(), interval: float = 1.0,
                     smoothing: str = "Off"):
        """surface(), but with contours cut from it elsewhere, as in Civil 3D, running as
        smoothly as the ones drawn here: the smoothed contours are built into its triangles."""
        from . import contours

        made = self.surface(origin, spacing, lines, areas=areas)
        points, faces = made[:2]
        if smoothing == "Off" or not len(faces):
            return made
        foot = 0.3048 / UNITS[self.unit]
        runs = [run for _, run in lines if len(run) > 1]
        follow = contours.smoothed(contours.of_tin(points, faces, interval, least=2), smoothing,
                                   foot, lambda xy: breaklines.between(xy, runs, foot))
        return self.surface(origin, spacing, lines, areas=areas, follow=follow)

    def walls(self, origin, lines: list) -> list:
        """Breaklines as the surface can follow them: see breaklines.held_apart."""
        z = self.grid()
        have = np.isfinite(z)
        if not lines or not have.any():
            return lines
        z = z[tuple(ndimage.distance_transform_edt(~have, return_distances=False,
                                                   return_indices=True))]

        def height(xy):
            column = np.floor((xy[:, 0] - origin[0] - self.west) / self.cell).astype(np.int64)
            row = np.floor((self.north + origin[1] - xy[:, 1]) / self.cell).astype(np.int64)
            return z[row.clip(0, self.shape[0] - 1), column.clip(0, self.shape[1] - 1)] + origin[2]

        return breaklines.held_apart(lines, height, 0.3048 / UNITS[self.unit])

    def lines(self, origin, interval: float, spacing: float, lines=(),
              base: float = 0.0, smoothing: str = "Off", excluded=None, areas=()) -> list:
        """Contours of the surface at this spacing, as surface() makes it, left off where
        no ground was seen. excluded are (n, 3) points taken out of the ground by hand:
        where they were, the lines carry on across from the ground around."""
        from . import contours

        if areas:  # nothing measured inside them counts: the ground around carries across
            return self._without(origin, areas).lines(origin, interval, spacing, lines, base,
                                                      smoothing, excluded)
        lines = self.walls(origin, list(lines))
        made = self.surface(origin, spacing, lines)
        points, faces = made[:2]
        if len(faces):
            seen = np.isfinite(self.grid())
            if excluded is not None and len(excluded):
                column = ((excluded[:, 0] - self.west) / self.cell).astype(np.int64)
                row = ((self.north - excluded[:, 1]) / self.cell).astype(np.int64)
                taken = np.zeros(self.shape, bool)
                taken[row.clip(0, self.shape[0] - 1), column.clip(0, self.shape[1] - 1)] = True
                seen |= ndimage.binary_dilation(taken, iterations=max(int(round(1 / CELL)), 1))
            if self.filled is not None:
                seen |= self.filled
            middle = points[faces][:, :, :2].mean(axis=1)
            column = ((middle[:, 0] - origin[0] - self.west) / self.cell).astype(np.int64)
            row = ((self.north + origin[1] - middle[:, 1]) / self.cell).astype(np.int64)
            keep = seen[row.clip(0, self.shape[0] - 1), column.clip(0, self.shape[1] - 1)]
            if lines:  # a wall is crossed whatever the cloud saw of its face
                runs = [run for _, run in lines if len(run) > 1]
                lost = np.flatnonzero(~keep)
                keep[lost] = breaklines.between(points[faces[lost]][:, :, :2].mean(axis=1), runs,
                                                0.3048 / UNITS[self.unit])
            faces = faces[keep]
        foot = 0.3048 / UNITS[self.unit]
        runs = [run for _, run in lines if len(run) > 1]
        return contours.smoothed(contours.of_tin(points, faces, interval, base), smoothing, foot,
                                 lambda xy: breaklines.between(xy, runs, foot))

    def contours(self, origin, interval: float, base: float = 0.0, least: int = 20) -> list:
        """(height, (n, 2) east and north) in project coordinates."""
        from photogrammetry.pipeline import outputs

        z = self.grid() + origin[2]
        span = np.nanmax(z) - np.nanmin(z) if not np.isnan(z).all() else 0.0
        if span / interval > 2000:
            raise ValueError("That interval makes too many contours. Use a bigger one.")
        return outputs.contours(z, self.west + origin[0], self.north + origin[1], self.cell,
                                base, interval, least)
