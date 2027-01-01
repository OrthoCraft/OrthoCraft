"""Orthomosaic from the calibrated photos, on a surface made from the tie points.

1. Every tie point the matcher found is placed again with the calibrated cameras
   and gridded into a surface.
2. On a coarse grid over the site, each place is given to the photo looking most
   nearly straight down at it, with a narrow feather where two photos meet.
   With a dense cloud, photos are marked down where something moved, glared or hides the
   view (see choose), and trees are drawn on a smoother surface.
3. Each photo is opened once and its part is drawn at full resolution. Photos are matched to
   each other in brightness, and each part of the site keeps about the exposure its own had.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from functools import partial

import numpy as np
from osgeo import gdal, ogr
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from ..core.preview import calibration_key
from ..core import classes, adjust as ba, georef
from ..core import breaklines, dem
from ..core.area import Area, outlines
from ..core.changes import DENSE_STALE
from ..core.crs import definition
from ..core.options import OrthoOptions
from ..core.project import ROLE_CONTROL, UNITS, Products, Project, Results
from .. import native
from . import densesurface, mosaic_edit, outputs
from .choose import Choice, SmallPhotos, fill_pits
from .objects import Objects

STEP = 8  # output pixels between the nodes of the coarse grid
DROP = 1.0  # metres: nodes this far apart in height have an edge between them, an eave say
PAST = 0.08  # metres: what is in a photo's way is looked for from twice this far out
FADE = 0.3  # metres over which the redrawing of a roof's edge hands back to the rest
NEAR = 1.5  # metres around a place searched for what may hide it
FAT = 0.6  # metres a roof in the cloud may reach past the real one
UNSEEN = 100.0  # how much a photo is marked down on a pixel it cannot see, past an edge
DSM_EVERY = 2  # nodes between the cells of the sparse surface model and the overlap map
FEATHER = 0.015  # how quickly one photo takes over from another
TREE_FEATHER = 0.004  # the same on trees, where a blend of two photos is a blur
KNEE = 205.0  # brightness above which colours are eased toward white, not cut off
OWN_LIGHT = 0.85  # how much of the exposure its photos had each part of the site keeps
_LIGHT_EVERY = 8  # nodes between the places where that exposure is worked out
EDGE = 0.01  # part of each photo's border that is not used
REACH = 6.0  # metres the surface is trusted beyond the nearest tie point
_CHUNK = 1024  # output pixels square drawn at a time
_EMPTY = -9999.0
BLOCKED = 1.0  # how much less a photo counts where something is in its way
CLEARANCE = 0.15  # metres the surface must rise above the line of sight to block it
SIGHT = 25.0  # metres along the line of sight that are checked


PREVIEW = 32  # the report's preview is this many times coarser


def preview(project: Project, folder: Path, progress) -> str:
    """A quick, coarse orthomosaic for the quality report. Returns its path."""
    products, _ = run(project, folder, progress, coarse=PREVIEW)
    return products.preview


def run(project: Project, folder: Path, progress, coarse: int = 1) -> tuple[Products, Results]:
    """folder is the calibration's working folder. coarse > 1 makes the report's preview."""
    results = project.results
    if not results.model or not (folder / "model.npz").exists():
        raise ValueError("Run Calibration first.")
    cameras = _cameras(project)
    if len(cameras) < 3:
        raise ValueError("The calibrated photos can't be found. Use Relink Photos on the Photos page.")
    out = folder.parent / ("ortho" if coarse == 1 else "preview")
    out.mkdir(parents=True, exist_ok=True)
    unit = UNITS[project.crs.unit]
    origin = np.array(results.model["origin"])

    dense = project.products.dense
    dense = bool(coarse == 1 and dense and Path(dense).exists()
                 and not project.settings.get(DENSE_STALE))
    progress(0.0, "Making the surface from " + ("the dense cloud" if dense else "tie points"))
    control = np.array([(np.array([p.e, p.n, p.z]) - origin) * unit
                        for p in project.points
                        if p.role == ROLE_CONTROL and p.uses_height]).reshape(-1, 3)
    options = OrthoOptions.of(project)
    if dense:
        surface = _Surface.from_cloud(Path(project.products.dense), origin, unit, control,
                                      options.noise_filter, options.smoothing)
    else:
        surface = _Surface(np.vstack([_tie_points(folder, cameras), control]))

    pixel = results.gsd * unit * coarse  # metres
    # With an outline on the AREA layer, nothing beyond it is worked out, only a little to
    # spare so that the trimmed edge is complete.
    near = Area.of(project, origin, margin=1.0)
    low, high = surface.low, surface.high
    if near:
        corners = np.vstack([(p - origin[:2]) * unit for p in outlines(project)])
        low = np.maximum(low, corners.min(axis=0) - 1.0)
        high = np.minimum(high, corners.max(axis=0) + 1.0)
        if (high <= low).any():
            raise ValueError("The drawn area is nowhere near the site. Check the outline on the "
                             "AREA layer, or delete it to map the whole site.")
    west, south = low
    width = int(np.ceil((high[0] - west) / (STEP * pixel))) * STEP
    height = int(np.ceil((high[1] - south) / (STEP * pixel))) * STEP
    north = south + height * pixel
    ex = west + (np.arange(width // STEP + 1) * STEP) * pixel
    ny = north - (np.arange(height // STEP + 1) * STEP) * pixel
    ground, trusted = surface.at(ex, ny)
    if near:
        trusted &= near.contains(np.stack(np.meshgrid(ex, ny), axis=-1).reshape(-1, 2)
                                 ).reshape(trusted.shape)
    heights = ground  # as measured, for the saved surface model
    if dense:
        ground = fill_pits(surface.at(ex, ny, drawing=True)[0], STEP * pixel)
    above_ground = float(np.median(ground))

    progress(0.05, "Choosing which photo shows each place")
    nadir = np.full(ground.shape, -np.inf, np.float32)
    overlap = np.zeros(ground.shape, np.float32)
    clear = np.zeros(ground.shape, bool)  # nodes that at least one photo can see

    painter = native.painter()  # None: everything on the processor
    checked: dict[str, tuple] = {}  # what each camera cannot see, kept for later passes

    def hide(camera) -> None:
        """Work out what a camera cannot see: hidden itself, and just beside that."""
        view = _view(camera, ex, ny, ground, painter=painter)
        if not view:
            return
        # Every second node is enough to tell, and takes a quarter of the time.
        rows, columns = (slice((part.start + 1) // 2, (part.stop + 1) // 2) for part in view[0])
        blocked = _blocked(camera[3], ex[::2][columns], ny[::2][rows], ground[::2, ::2],
                           (rows, columns), 2 * STEP * pixel, painter)
        # The surface's edge can sit just inside the real eave, so keep a little away.
        behind = ndimage.binary_dilation(blocked)
        close = ndimage.binary_dilation(blocked, iterations=3)
        checked[camera[1]] = (np.packbits(behind), np.packbits(close), blocked.shape,
                              (rows.start, columns.start))

    def hidden_from(camera, window):
        """(hidden, hidden or close to it) at the nodes of a window."""
        *packed, shape, first = checked[camera[1]]
        rows, columns = (np.arange(part.start, part.stop) // 2 - start
                         for part, start in zip(window, first))
        inside = np.ix_((rows >= 0) & (rows < shape[0]), (columns >= 0) & (columns < shape[1]))
        at = np.ix_(np.clip(rows, 0, shape[0] - 1), np.clip(columns, 0, shape[1] - 1))
        found = []
        for bits in packed:
            blocked = np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)
            part = np.zeros((len(rows), len(columns)), bool)
            part[inside] = blocked[at][inside]
            found.append(part)
        return found

    drawn_on = ground  # the surface, smoother under trees once the photos have been compared

    def look(i, camera):
        view = _view(camera, ex, ny, drawn_on, painter=painter)
        if view and dense:
            # A photo whose view of a spot is blocked by a roof or tree hands it to another.
            # It is only marked down, so a spot no photo can see is still filled.
            window, uv, score, seen = view
            view = window, uv, score - BLOCKED * choice.against(i, window), seen
        return view

    for left in out.glob("mosaic*.tmp"):
        _discard(left)
    gains, falloff = _light(folder, cameras, lambda f: progress(0.05 + 0.05 * f, "Evening out brightness"))
    lit = _own_light(cameras, gains, ex, ny, ground)

    things = Objects(ground, trusted, STEP * pixel) if dense else None
    tree = None
    if dense:
        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            for done, _ in enumerate(pool.map(hide, cameras)):
                progress(0.10 + 0.05 * (done + 1) / len(cameras), "Finding what each photo cannot see")
        choice = Choice(ground, trusted, STEP * pixel, things.owner)
        photos = SmallPhotos(cameras, out, lambda f: progress(0.15 + 0.03 * f, "Comparing the photos"))
        try:
            choice.look(cameras, photos, gains, falloff,
                        lambda camera, r, c: _view(camera, ex[c], ny[r], ground[r, c], above_ground,
                                                   painter),
                        lambda i, r, c: hidden_from(cameras[i], (r, c)),
                        lambda f: progress(0.18 + 0.22 * f, "Comparing the photos"), painter)
        finally:
            photos.close()
        drawn_on, tree = choice.ground, choice.tree
        things.trim(choice.green)
    begin = 0.4 if dense else 0.2
    for i, camera in enumerate(cameras):
        view = look(i, camera)
        if view:
            window, _, score, seen = view
            nadir[window] = np.where(seen, np.maximum(nadir[window], score), nadir[window])
            overlap[window] += seen
            if things:
                clear[window] |= seen & ~hidden_from(camera, window)[0]
                things.offer(i, window, score, seen)

    handle, name = tempfile.mkstemp(".tmp", "mosaic", out)
    os.close(handle)
    mosaic_file = Path(name)
    mosaic = np.memmap(mosaic_file, np.uint8, "w+", shape=(height, width, 3))
    total = np.zeros(ground.shape, np.float32)
    filled = []
    try:
        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            def wanted():
                # Weights depend on the photos before, so they are worked out in order; only
                # reading the photos runs ahead.
                for i, camera in enumerate(cameras):
                    view = look(i, camera)
                    if not view:
                        continue
                    weighed = weigh(i, view)
                    if weighed is not None:
                        yield camera[0], (i, *weighed)

            def weigh(i, view):
                window, uv, score, seen = view
                feather = (FEATHER if tree is None
                           else FEATHER + (TREE_FEATHER - FEATHER) * tree[window])
                weight = np.where(seen & trusted[window],
                                  np.exp((score - np.where(seen, nadir[window], 0)) / feather), 0)
                weight = np.where(weight > 0.05, weight, 0).astype(np.float32)
                if things:
                    weight = things.weigh(i, window, weight, seen & trusted[window])
                if not weight.any():
                    return None
                before = total[window].copy()  # what the photos ahead of this one add up to
                total[window] += weight
                return window, uv, weight, before

            for (i, window, uv, weight, before), photo in _read_ahead(wanted(), min(coarse, 8)):
                progress(begin + (0.82 - begin) * i / len(cameras), f"Drawing: photo {i + 1} of {len(cameras)}")
                _draw(pool, mosaic, photo, gains[i], window, uv, weight, before, falloff,
                      lit[window], painter)
        if dense and coarse == 1:
            edges = _Edges(surface, ground, tree, total > 0, west, north, pixel)
            edges.draw(cameras, gains, falloff, lit, mosaic,
                       lambda camera: _view(camera, ex, ny, drawn_on, painter=painter),
                       lambda f: progress(0.82 + 0.03 * f, "Drawing: roof edges"), painter)
        if dense:
            woods = ndimage.binary_dilation(tree > 0, iterations=max(int(1 / (STEP * pixel)), 1))
            filled = _fill_hidden(mosaic, ground, trusted & (overlap > 0) & ~clear & ~woods,
                                  int(round(2.0 / (STEP * pixel))))
        progress(0.85, "Saving the orthomosaic")
        corner = origin[:2] + np.array([west, north]) / unit
        wkt = georef.wkt(project.crs)
        drawn = outlines(project)  # an outline on the AREA layer trims the map to itself
        if coarse > 1:
            made = out / f"preview_{calibration_key(results)}.tif"
            for old in out.glob("preview_*"):
                _discard(old)
            _save_mosaic(made, mosaic, total > 0, corner, pixel / unit, wkt, lambda f: None,
                         inside=drawn)
            products = Products(**vars(project.products))
            products.preview = str(made)
            return products, results
        ortho, unfinished = out / "orthomosaic.tif", out / "orthomosaic.new.tif"
        _save_mosaic(unfinished, mosaic, total > 0, corner, pixel / unit, wkt,
                     lambda f: progress(0.85 + 0.12 * f, "Saving the orthomosaic"),
                     () if options.fill_hidden else filled, drawn)
        _replace(unfinished, ortho)
        mosaic_edit.forget(out)
        _save_filled(out / mosaic_edit.FILLED, filled, corner, pixel / unit, definition(project.crs),
                     options.fill_hidden)
        wanted = max(results.gsd * options.resolution if options.resolution else options.custom,
                     results.gsd)
        if wanted > 1.001 * results.gsd:  # drawn at full detail, then averaged down
            progress(0.97, "Resampling the orthomosaic")
            outputs.resample(ortho, wanted)
    finally:
        if painter:
            painter.release()
        del mosaic
        _discard(mosaic_file)

    progress(0.98, "Saving the surface model")
    cell = DSM_EVERY * STEP * pixel / unit
    node_corner = corner + np.array([-cell / 2, cell / 2])  # nodes are cell centres
    dsm = out / ("dsm.tif" if dense else "sparse_dsm.tif")
    every = slice(None, None, DSM_EVERY), slice(None, None, DSM_EVERY)
    area = Area.of(project, origin, margin=0.0)  # the surface model is trimmed alike
    within = True
    if area:
        within = area.contains(np.column_stack(
            [np.tile(ex, len(ny)), np.repeat(ny, len(ex))])).reshape(trusted.shape)
    if dense:  # on its own finer grid; the photos were drawn on the usual one
        fine = _Surface.from_cloud(Path(project.products.dense), origin, unit, control,
                                   options.noise_filter, options.smoothing,
                                   options.dsm_cell / 100)
        _save_surface(dsm, fine, area, west, north, width * pixel, height * pixel,
                      origin, unit, wkt, project)
        del fine
    else:
        heights = np.where(trusted & within, heights / unit + origin[2], _EMPTY)
        _save_grid(dsm, heights[every], node_corner, cell, wkt, _EMPTY)
    counts = out / "overlap.tif"
    _save_grid(counts, np.where(trusted, overlap, 0)[every], node_corner, cell, georef.flat(wkt), 0)

    def sample(east, north_):  # project coordinates in, heights in the project's unit out
        z, ok = surface.at((east - origin[0]) * unit, (north_ - origin[1]) * unit)
        if area:
            at = np.stack(np.meshgrid((east - origin[0]) * unit, (north_ - origin[1]) * unit),
                          axis=-1)
            ok = ok & area.contains(at.reshape(-1, 2)).reshape(ok.shape)
        return z / unit + origin[2], ok

    outputs.write(options, out, sample, origin[:2] + low / unit, origin[:2] + high / unit,
                  results.gsd, wkt, unit, project.crs.unit,
                  lambda f, m: progress(0.98 + 0.02 * f, m),
                  partial(classes.ground_grid, project) if options.classified_ground else None)

    products = Products(**vars(project.products))
    products.orthomosaic, products.overlap = str(ortho), str(counts)
    products.dsm, products.sparse_dsm = (str(dsm), "") if dense else ("", str(dsm))
    return products, results


def _discard(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except PermissionError:  # still mapped after a failure; removed on the next run
        pass


def _replace(new: Path, old: Path) -> None:
    """Put the finished orthomosaic, and its world file, where the last one was."""
    try:
        os.replace(new, old)
    except PermissionError as exc:
        raise ValueError(f"{old.name} is open in another program. Close it there and run "
                         "Orthomosaic again.") from exc
    os.replace(new.with_suffix(".tfw"), old.with_suffix(".tfw"))


def _cameras(project: Project) -> list[tuple]:
    """(path, name, rotation, centre in metres from the origin, lens) for each photo."""
    model = project.results.model
    unit = UNITS[project.crs.unit]
    origin = np.array(model["origin"])
    lenses = np.array(model["lenses"])
    path = {Path(p.path).name: p.path for p in project.photos if Path(p.path).exists()}
    return [(path[c.photo], c.photo, np.array(c.rotation).reshape(3, 3),
             (np.array(c.computed) - origin) * unit, lenses[c.lens])
            for c in project.results.cameras if c.rotation and c.photo in path]


def _tie_points(folder: Path, cameras, numbered: bool = False):
    """All matched tie points, placed with the calibrated cameras.

    numbered also returns each one's number in the alignment."""
    with np.load(folder / "model.npz") as data:
        names, cam, point, xy = (data[k] for k in ("names", "obs_cam", "obs_point", "obs_xy"))
    index = {name: i for i, (_, name, *_) in enumerate(cameras)}
    renumber = np.array([index.get(Path(str(n)).name, -1) for n in names])
    cam = renumber[cam]
    cam, point, xy = cam[cam >= 0], point[cam >= 0], xy[cam >= 0].astype(float)
    ids, point = np.unique(point, return_inverse=True)
    R = np.array([c[2] for c in cameras])
    C = np.array([c[3] for c in cameras])
    lens = np.array([c[4] for c in cameras])

    ideal = ba.undistort(lens[cam], xy)
    ray = np.einsum("nji,nj->ni", R[cam], np.column_stack([ideal, np.ones(len(cam))]))
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    across = np.eye(3) - ray[:, :, None] * ray[:, None, :]
    count = point.max() + 1
    A, b = np.zeros((count, 3, 3)), np.zeros((count, 3))
    np.add.at(A, point, across)
    np.add.at(b, point, np.einsum("nij,nj->ni", across, C[cam]))
    fixed = np.linalg.eigvalsh(A)[:, 0] > 0.004  # rays far enough from parallel
    X = np.zeros((count, 3))
    X[fixed] = np.linalg.solve(A[fixed], b[fixed][..., None])[..., 0]

    uv, parts = ba.see(R[cam], C[cam], lens[cam], X[point])
    depth = parts[0][:, 2]
    miss = np.where(depth > 0, np.linalg.norm(uv - xy, axis=1), 1e9)
    worst = np.zeros(count)
    np.maximum.at(worst, point, miss)
    good = fixed & (worst < 3.0)
    return (X[good], ids[good]) if numbered else X[good]


class _Surface:
    """Ground heights on a regular grid."""

    def __init__(self, points: np.ndarray):
        """From scattered tie points."""
        low, high = np.percentile(points[:, :2], [0.05, 99.95], axis=0)
        inside = np.all((points[:, :2] >= low) & (points[:, :2] <= high), axis=1)
        points = points[inside]
        self.cell = max(1.5 * np.sqrt(np.prod(high - low) / len(points)), 0.3)
        self.low, self.high = low - REACH, high + REACH
        size = np.ceil((self.high - self.low) / self.cell).astype(int) + 1
        column, row = ((points[:, :2] - self.low) / self.cell).astype(int).T
        key = row * size[0] + column
        order = np.lexsort((points[:, 2], key))
        keys, start, number = np.unique(key[order], return_index=True, return_counts=True)
        grid = np.full(size[0] * size[1], np.nan)
        grid[keys] = points[order[start + number // 2], 2]  # the middle height in each cell
        grid = grid.reshape(size[1], size[0])

        # A cell far from its neighbours is a mismatch.
        filled = grid[tuple(ndimage.distance_transform_edt(
            np.isnan(grid), return_distances=False, return_indices=True))]
        around = ndimage.median_filter(filled, 7)
        spread = max(np.nanmedian(np.abs(grid - around)), 0.05)
        grid[np.abs(grid - around) > 8 * spread] = np.nan

        have = ~np.isnan(grid)
        rows, columns = np.nonzero(have)
        xy = np.column_stack([columns, rows])
        missing = np.column_stack(np.nonzero(~have)[::-1])
        values = LinearNDInterpolator(xy, grid[have])(missing)
        beyond = np.isnan(values)
        values[beyond] = NearestNDInterpolator(xy, grid[have])(missing[beyond])
        grid[~have] = values
        self.grid = ndimage.gaussian_filter(ndimage.median_filter(grid, 3), 0.7)
        near = ndimage.distance_transform_edt(~have) * self.cell <= REACH
        self.trusted = ndimage.binary_fill_holes(near)

    @classmethod
    def from_cloud(cls, path: Path, origin: np.ndarray, unit: float, control: np.ndarray,
                   noise_filter: bool = False, smoothing: str = "medium",
                   finest: float = densesurface.CELL) -> "_Surface":
        surface = cls.__new__(cls)
        (surface.grid, surface.trusted, surface.cell, surface.low, surface.high,
         surface.drawn) = densesurface.build(path, origin, unit, control, REACH, noise_filter,
                                             smoothing, gutters=True, finest=finest)
        return surface

    drawn = None  # the grid photos are laid on, where it differs from the measured one

    def at(self, east: np.ndarray, north: np.ndarray, drawing: bool = False):
        """Heights, and whether they can be trusted, at every (north, east)."""
        grid = self.drawn if drawing and self.drawn is not None else self.grid
        column = (east - self.low[0]) / self.cell - 0.5
        row = (north - self.low[1]) / self.cell - 0.5
        rows, columns = np.meshgrid(row, column, indexing="ij")
        ground = ndimage.map_coordinates(grid, [rows, columns], order=1, mode="nearest")
        trusted = ndimage.map_coordinates(self.trusted.astype(np.uint8), [rows, columns], order=0,
                                          mode="constant")
        return ground.astype(np.float32), trusted.astype(bool)


def _blocked(C, east, north, ground, window, spacing: float, painter=None) -> np.ndarray:
    """Which nodes of the window the surface hides from a camera at C."""
    if painter:
        try:
            return painter.blocked(ground, window, east, north, C, spacing, SIGHT, CLEARANCE)
        except RuntimeError as exc:  # the card gave up: the processor does this one
            print(f"Drawing on the processor: {exc}", file=sys.stderr)
    E, N = np.meshgrid(east, north)
    base = ground[window]
    away = np.maximum(np.hypot(C[0] - E, C[1] - N), 1e-6)
    step_e, step_n = (C[0] - E) / away, (C[1] - N) / away
    rise = (C[2] - base) / away  # height gained by the line of sight per metre
    row0, column0 = np.mgrid[window[0], window[1]].astype(np.float32)
    blocked = np.zeros(base.shape, bool)
    top = float(ground.max())
    for along in np.arange(2 * spacing, SIGHT, max(2 * spacing, 0.3)):
        height = base + rise * along + CLEARANCE
        if (height > top).all():
            break
        at = [row0 - step_n * (along / spacing), column0 + step_e * (along / spacing)]
        blocked |= (away > along) & (ndimage.map_coordinates(ground, at, order=0,
                                                             mode="nearest") > height)
    return blocked


def _lens(lens, x, y):
    """Pixel positions of rays given as x, y one unit in front of the camera."""
    fx, fy, cx, cy, k1, k2, p1, p2 = lens[:8]
    k3 = lens[8] if len(lens) > 8 else 0.0
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    u = fx * (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx
    v = fy * (y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy
    return u, v


class _Edges:
    """Where the surface drops, such as past an eave, the map is drawn again pixel by pixel.

    Everywhere else photo positions are interpolated between nodes, which is right on anything
    smooth but drags a photo from the roof to the ground across a drop, leaving wavy copies of
    the gutter. Here each pixel has its own height, and takes only photos that can see it."""

    def __init__(self, surface, ground, tree, covered, west: float, north: float, pixel: float):
        spacing = STEP * pixel
        self.surface = surface
        grid = surface.grid if surface.drawn is None else surface.drawn
        self.grid = self.solid = grid
        corner = lambda a: np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]])
        heights = corner(ground)
        # Trees keep their smoothed surface.
        cells = ((np.ptp(heights, axis=0) > DROP) & ~corner(tree > 0).any(0)
                 & corner(covered).all(0))
        # How far each node is from a drop, to fade the redrawing out into the rest.
        away = ndimage.distance_transform_edt(~cells).astype(np.float32) * spacing
        cells = (ndimage.binary_dilation(cells, iterations=max(round(FAT / spacing), 1))
                 & corner(covered).all(0) & ~corner(tree > 0).any(0))
        # The highest thing near each place, which may hide it from a photo.
        above = ndimage.maximum_filter(ground, 2 * round(NEAR / spacing) + 1)
        r, c = np.nonzero(cells)
        # The cloud's roofs often reach a little past the real ones. A pixel up there, placed
        # by a photo taken from the roof's side, would look past the eave at ground further
        # off, so within FAT of a drop only photos from the open side are used. Theirs look
        # in under the eave instead, and see real roof just as well.
        smooth = ndimage.uniform_filter(ground, 2 * round(FAT / spacing) + 1)
        south, east_ = np.gradient(smooth)
        steep = np.maximum(np.hypot(south, east_), 1e-9)
        drops = ground - ndimage.minimum_filter(ground, 2 * round(FAT / spacing) + 1) > DROP
        out_e = np.where(drops, -east_ / steep, 0)[r, c]
        out_n = np.where(drops, south / steep, 0)[r, c]
        self.out_e = np.repeat(out_e.astype(np.float32), STEP * STEP)
        self.out_n = np.repeat(out_n.astype(np.float32), STEP * STEP)
        inner = np.arange(STEP)
        t = (inner + 0.5) / STEP
        a, b, e, f = corner(np.pad(away, (0, 1), "edge"))[:, r, c][..., None, None]
        near = ((a * (1 - t) + b * t) * (1 - t[:, None]) + (e * (1 - t) + f * t) * t[:, None])
        self.near = near.astype(np.float32).ravel()
        self.cell_row, self.cell_column = r, c
        self.top = np.repeat(corner(above).max(0)[r, c], STEP * STEP)
        self.rows = (r[:, None] * STEP + np.repeat(inner, STEP)).ravel()
        self.columns = (c[:, None] * STEP + np.tile(inner, STEP)).ravel()
        self.east = west + (self.columns + 0.5) * pixel
        self.north = north - (self.rows + 0.5) * pixel
        self.z = self._height(self.grid, self.east, self.north)

    def draw(self, cameras, gains, falloff, lit, mosaic, view, progress, painter=None) -> None:
        count = len(self.rows)
        if not count:
            return
        if painter:
            try:
                painter.edges_open(self.east, self.north, self.z, self.top, self.out_e, self.out_n,
                                   lit[self.rows // STEP, self.columns // STEP], self.solid,
                                   self.surface.low, self.surface.cell)
                self._each(cameras, view, progress,
                           lambda camera, i, image, part: self._add_on_card(
                               painter, camera, gains[i], falloff, image, part))
                self._paint(mosaic, *painter.edges_read(count))
                return
            except RuntimeError as exc:  # out of memory, say: the processor does it all
                print(f"Drawing roof edges on the processor: {exc}", file=sys.stderr)
            finally:
                painter.edges_close()
        colour = np.zeros((count, 3), np.float32)
        total = np.zeros(count, np.float32)
        best = np.full(count, -np.inf, np.float32)  # most straight-down photo that sees it

        def add(camera, gain, image, part) -> None:
            _, _, R, C, lens = camera
            e, n, z = self.east[part], self.north[part], self.z[part]
            seen = np.column_stack([e - C[0], n - C[1], z - C[2]]) @ R.T
            depth = np.maximum(seen[:, 2], 0.1)
            x, y = seen[:, 0] / depth, seen[:, 1] / depth
            u, v = _lens(lens, x, y)
            height, width = image.shape[:2]
            margin = EDGE * width
            ok = ((seen[:, 2] > 0.1) & (np.hypot(x, y) < 1.2) & (u > margin) & (u < width - margin)
                  & (v > margin) & (v < height - margin))
            score = (-np.hypot(e - C[0], n - C[1]) / (C[2] - z)).astype(np.float32)
            ok &= score > best[part] - 8 * FEATHER  # no others can add anything
            at = np.flatnonzero(ok)
            score = score[at] - UNSEEN * self._hidden(C, e[at], n[at], z[at], self.top[part[at]])
            to = part[at]
            score -= UNSEEN * ((C[0] - e[at]) * self.out_e[to] + (C[1] - n[at]) * self.out_n[to] < 0)
            keeps = score > best[part[at]] - 8 * FEATHER
            at, score = at[keeps], score[keeps].astype(np.float32)
            if not len(at):
                return
            to = part[at]
            newer = np.maximum(best[to], score)
            keep = np.exp((best[to] - newer) / FEATHER)  # what was there counts for this much
            share = np.exp((score - newer) / FEATHER)
            best[to] = newer
            u = np.clip(u[at] - 0.5, 0, width - 1.001)
            v = np.clip(v[at] - 0.5, 0, height - 1.001)
            x0, y0 = u.astype(np.int32), v.astype(np.int32)
            fx, fy = (u - x0)[:, None], (v - y0)[:, None]
            found = ((image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx) * (1 - fy)
                     + (image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx) * fy)
            centre = np.array([width, height]) / 2
            out = (((u - centre[0]) ** 2 + (v - centre[1]) ** 2) / (centre @ centre))[:, None]
            found = found * gain * np.exp(-(falloff[0] + falloff[1] * out) * out)
            found = _ease(found * lit[self.rows[to] // STEP, self.columns[to] // STEP][:, None])
            colour[to] = colour[to] * keep[:, None] + found * share[:, None]
            total[to] = total[to] * keep + share

        with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
            def add_all(camera, i, image, part):
                size = 200_000
                list(pool.map(lambda s: add(camera, gains[i], image, part[s:s + size]),
                              range(0, len(part), size)))

            self._each(cameras, view, progress, add_all)
        self._paint(mosaic, colour, total)

    def _each(self, cameras, view, progress, add) -> None:
        """add(camera, i, image, pixels) for every photo that sees some of them."""
        def parts():
            for i, camera in enumerate(cameras):
                progress(i / len(cameras))
                found = view(camera)
                if not found:
                    continue
                (rows, columns), _, _, _ = found
                inside = ((self.cell_row >= rows.start) & (self.cell_row < rows.stop - 1)
                          & (self.cell_column >= columns.start)
                          & (self.cell_column < columns.stop - 1))
                part = np.flatnonzero(np.repeat(inside, STEP * STEP))
                if len(part):
                    yield camera[0], (camera, i, part)

        for (camera, i, part), (image, _) in _read_ahead(parts()):
            add(camera, i, image, part)

    def _add_on_card(self, painter, camera, gain, falloff, image, part) -> None:
        _, _, R, C, lens = camera
        painter.photo(image)
        painter.edges_add(part, C, R, lens, gain, falloff, EDGE, SIGHT, PAST, DROP, FEATHER, UNSEEN,
                          KNEE)

    def _paint(self, mosaic, colour, total) -> None:
        some = np.flatnonzero(total > 0)
        share = np.clip((FAT - self.near[some]) / FADE, 0, 1)[:, None]
        at = self.rows[some], self.columns[some]
        before = mosaic[at].astype(np.float32)
        found = colour[some] / total[some, None]
        mosaic[at] = np.clip(before + (found - before) * share + 0.5, 0, 255).astype(np.uint8)

    def _hidden(self, C, east, north, z, top):
        """Whether something stands between each point and the camera at C."""
        hidden = np.zeros(len(z), bool)
        low = np.flatnonzero(z < top - DROP)  # nothing is in the way of what is up top
        if not len(low):
            return hidden
        e, n, h = east[low], north[low], z[low]
        away = np.maximum(np.hypot(C[0] - e, C[1] - n), 1e-6)
        step_e, step_n = (C[0] - e) / away, (C[1] - n) / away
        rise = (C[2] - h) / away
        top = top[low]
        cell = self.surface.cell
        left = np.arange(len(low))
        for along in np.arange(2 * PAST, SIGHT, 1.5 * cell):
            line = h[left] + rise[left] * along + cell
            going = line <= top[left]
            left, line = left[going], line[going]
            if not len(left):
                break
            met = self._height(self.solid, e[left] + step_e[left] * along,
                               n[left] + step_n[left] * along) > line
            hidden[low[left[met]]] = True
            left = left[~met]
        return hidden

    def _height(self, grid, east, north):
        """A point is on the roof or below it, never between: across a drop, the height of
        whichever side is nearer, with the dividing line drawn smoothly between cells."""
        low, cell = self.surface.low, self.surface.cell
        height, width = grid.shape
        column = np.clip((east - low[0]) / cell - 0.5, 0, width - 1.001)
        row = np.clip((north - low[1]) / cell - 0.5, 0, height - 1.001)
        c, r = column.astype(np.intp), row.astype(np.intp)
        fc, fr = column - c, row - r
        a, b, d, e = grid[r, c], grid[r, c + 1], grid[r + 1, c], grid[r + 1, c + 1]
        blend = (a * (1 - fc) + b * fc) * (1 - fr) + (d * (1 - fc) + e * fc) * fr
        top = np.maximum(np.maximum(a, b), np.maximum(d, e))
        foot = np.minimum(np.minimum(a, b), np.minimum(d, e))
        return np.where(top - foot > DROP, np.where(blend > (top + foot) / 2, top, foot), blend)


def _view(camera, east, north, ground, level: float | None = None, painter=None):
    """Where one photo sees the coarse grid.

    Returns (window, pixel positions, how straight down, which nodes are seen).
    level: the usual height of the site, when ground is only a part of it.
    """
    path, _, R, C, lens = camera
    width, height = 2 * lens[2], 2 * lens[3]
    above = C[2] - (float(np.median(ground)) if level is None else level)
    if above <= 0:
        return None
    reach = above * 1.3 * np.hypot(width, height) / (2 * lens[0])
    columns = np.flatnonzero(np.abs(east - C[0]) <= reach)
    rows = np.flatnonzero(np.abs(north - C[1]) <= reach)
    if len(columns) < 2 or len(rows) < 2:
        return None
    window = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
    if painter:
        try:
            u, v, score, seen = painter.view(east[window[1]], north[window[0]], ground[window], C,
                                             R, lens, EDGE, above)
            return window, np.stack([u, v]), score, seen
        except RuntimeError as exc:
            print(f"Drawing on the processor: {exc}", file=sys.stderr)
    E, N = np.meshgrid(east[window[1]], north[window[0]])
    X = np.stack([E - C[0], N - C[1], ground[window] - C[2]], axis=-1)
    at = X @ R.T
    depth = at[..., 2]
    safe = np.where(depth > 0.1, depth, 0.1)
    x, y = at[..., 0] / safe, at[..., 1] / safe
    # Far outside the picture the lens formula folds back on itself.
    sane = (depth > 0.1) & (np.hypot(x, y) < 1.2)
    u, v = _lens(lens, x, y)
    margin = EDGE * width
    seen = sane & (u > margin) & (u < width - margin) & (v > margin) & (v < height - margin)
    u, v = np.where(sane, u, -1e6), np.where(sane, v, -1e6)
    score = (-np.hypot(E - C[0], N - C[1]) / above).astype(np.float32)
    return window, np.stack([u, v]).astype(np.float32), score, seen


def _light(folder: Path, cameras, progress) -> tuple[np.ndarray, np.ndarray]:
    """A brightness factor per photo and colour, so neighbours match, and the lenses' shading
    toward the corners (see _solve_light)."""
    with np.load(folder / "model.npz") as data:
        names, cam, point, xy = (data[k] for k in ("names", "obs_cam", "obs_point", "obs_xy"))
    index = {name: i for i, (_, name, *_) in enumerate(cameras)}
    cam = np.array([index.get(Path(str(n)).name, -1) for n in names])[cam]
    some = (cam >= 0) & (point % max(int(point.max()) // 40_000, 1) == 0)
    cam, point, xy = cam[some], point[some], xy[some]

    def read(i):
        with Image.open(cameras[i][0]) as image:
            full = image.width
            image.draft("RGB", (image.width // 8, image.height // 8))
            small = np.asarray(image.convert("RGB"))
        mine = np.flatnonzero(cam == i)
        at = (xy[mine] * small.shape[1] / full).astype(int)
        at = np.clip(at, 0, [small.shape[1] - 1, small.shape[0] - 1])
        centre = np.array([small.shape[1], small.shape[0]]) / 2
        out = np.sum((at + 0.5 - centre) ** 2, axis=1) / np.sum(centre ** 2)
        return mine, small[at[:, 1], at[:, 0]], out

    colour = np.zeros((len(cam), 3))
    out = np.zeros(len(cam))  # squared distance from the middle, 1 at the corners
    with ThreadPoolExecutor(8) as pool:
        for done, (mine, values, far) in enumerate(pool.map(read, range(len(cameras)))):
            colour[mine], out[mine] = values, far
            progress((done + 1) / len(cameras))
    return _solve_light(point, cam, colour, out, len(cameras))


def _solve_light(point, cam, colour, out, cameras: int) -> tuple[np.ndarray, np.ndarray]:
    """What each photo and the lens add to the colour of the same ground points.

    point, cam: which point each sample is, and in which photo; colour: (n, 3); out: squared
    distance from the photo's middle, 1 at its corners. Returns (a factor per photo and
    colour, and (a, b) where a pixel is to be multiplied by exp(-(a*out + b*out**2)))."""
    log = np.log(colour + 4)
    _, point = np.unique(point, return_inverse=True)
    per_point = np.maximum(np.bincount(point), 1)
    per_camera = np.maximum(np.bincount(cam, minlength=cameras), 1)
    shape = np.column_stack([out, out ** 2])
    # Only what differs between the photos of one point says anything about the lens.
    moving = shape - np.column_stack([np.bincount(point, shape[:, k]) / per_point
                                      for k in range(2)])[point]
    gain = np.zeros((cameras, 3))
    falloff = np.zeros(2)
    for _ in range(40):
        shaded = shape @ falloff
        for c in range(3):
            surface = np.bincount(point, log[:, c] - gain[cam, c] - shaded) / per_point
            gain[:, c] = np.bincount(cam, log[:, c] - shaded - surface[point],
                                     cameras) / per_camera
        gain -= gain.mean(0)
        rest = (log - gain[cam]).mean(axis=1)
        rest -= (np.bincount(point, rest) / per_point)[point]
        falloff = np.linalg.lstsq(moving.T @ moving + 1e-9 * np.eye(2), moving.T @ rest,
                                  rcond=None)[0]
    # A lens only darkens outward, and not by more than about a third.
    corner = float(np.clip(falloff.sum(), -0.4, 0.0))
    falloff = falloff * (corner / falloff.sum()) if corner and falloff.sum() < 0 else np.zeros(2)
    return (np.exp(-np.clip(gain, -0.8, 0.8)).astype(np.float32), falloff.astype(np.float32))


def _own_light(cameras, gains, east, north, ground) -> np.ndarray:
    """A brightness factor at every node that brings back most of the exposure its photos had.

    The camera exposes for what is below it: longer over dark trees, shorter over white roofs.
    Photos are first matched to each other, which alone would leave trees dim and roofs burnt
    out. This factor depends only on the place and changes slowly, so it makes no seams."""
    every = slice(None, None, _LIGHT_EVERY)
    shape = ground[every, every].shape
    total, weight = np.zeros(shape), np.full(shape, 1e-6)
    level = float(np.median(ground))
    for camera, gain in zip(cameras, np.log(gains).mean(axis=1)):
        view = _view(camera, east[every], north[every], ground[every, every], level)
        if not view:
            continue
        window, uv, _, _ = view
        x, y = uv[0] / camera[4][2] - 1, uv[1] / camera[4][3] - 1  # -1 to 1 across the photo
        # Fades to nothing at the photo's border, so no edge of it shows.
        share = np.where((np.abs(x) < 1) & (np.abs(y) < 1), ((1 - x * x) * (1 - y * y)) ** 2, 0)
        total[window] += share * gain
        weight[window] += share
    factor = np.exp(-OWN_LIGHT * ndimage.gaussian_filter(total, 1) / ndimage.gaussian_filter(weight, 1))
    rows, columns = np.meshgrid(*(np.arange(n) / _LIGHT_EVERY for n in ground.shape), indexing="ij")
    return ndimage.map_coordinates(factor.astype(np.float32), [rows, columns], order=1, mode="nearest")


def _ease(colour: np.ndarray) -> np.ndarray:
    """Bright colours bent toward white, so what is in them still shows."""
    room = 255 - KNEE
    return np.where(colour > KNEE, KNEE + room * (1 - np.exp(-(colour - KNEE) / room)), colour)


def _stretch(nodes: np.ndarray) -> np.ndarray:
    """Coarse node values to every output pixel between them (at pixel centres)."""
    t = (np.arange(STEP, dtype=np.float32) + 0.5) / STEP
    h, w = nodes.shape
    wide = (nodes[:, :-1, None] * (1 - t) + nodes[:, 1:, None] * t).reshape(h, (w - 1) * STEP)
    return (wide[:-1, None, :] * (1 - t[:, None]) + wide[1:, None, :] * t[:, None]).reshape(
        (h - 1) * STEP, (w - 1) * STEP)


def _read(path, shrink: int = 1) -> tuple[np.ndarray, int]:
    """(a photo's pixels, its full width)."""
    with Image.open(path) as picture:
        full = picture.width
        if shrink > 1:  # JPEGs can be read small, many times faster
            picture.draft("RGB", (picture.width // shrink, picture.height // shrink))
        return np.asarray(picture.convert("RGB")), full


def _read_ahead(wanted, shrink: int = 1, ahead: int = 3):
    """For (path, item) pairs, yields (item, _read(path)) in order. The next few photos are
    opened while this one is being drawn."""
    with ThreadPoolExecutor(ahead) as readers:
        waiting = deque()
        for path, item in wanted:
            waiting.append((item, readers.submit(_read, path, shrink)))
            if len(waiting) > ahead:
                item, photo = waiting.popleft()
                yield item, photo.result()
        while waiting:
            item, photo = waiting.popleft()
            yield item, photo.result()


def _draw(pool, mosaic, photo, gain, window, uv, weight, total, falloff=(0.0, 0.0), lit=None,
          painter=None) -> None:
    """Blend one photo, as _read gave it, into the mosaic over its window of nodes."""
    image, full = photo
    if image.shape[1] != full:
        uv = uv * np.float32(image.shape[1] / full)
    height, width = image.shape[:2]
    centre = np.array([width, height], np.float32) / 2
    size = _CHUNK // STEP
    top, left = window[0].start, window[1].start

    corners = [(r, c) for r in range(0, weight.shape[0] - 1, size)
               for c in range(0, weight.shape[1] - 1, size)]
    if painter:
        try:
            painter.photo(image)
        except RuntimeError as exc:
            print(f"Drawing on the processor: {exc}", file=sys.stderr)
            painter = None

    def on_card(corner):
        r, c = corner
        part = slice(r, r + size + 1), slice(c, c + size + 1)
        if not weight[part].any():
            return
        rows, columns = ((n - 1) * STEP for n in weight[part].shape)
        at = (slice((top + r) * STEP, (top + r) * STEP + rows),
              slice((left + c) * STEP, (left + c) * STEP + columns))
        patch = np.array(mosaic[at])
        try:
            painter.blend(patch, weight[part], total[part], uv[0][part], uv[1][part],
                          np.ones_like(weight[part]) if lit is None else lit[part], STEP, gain,
                          falloff, KNEE)
        except RuntimeError as exc:
            print(f"Drawing on the processor: {exc}", file=sys.stderr)
            draw(corner)
        else:
            mosaic[at] = patch

    def draw(corner):
        r, c = corner
        part = slice(r, r + size + 1), slice(c, c + size + 1)
        if not weight[part].any():
            return
        new = _stretch(weight[part])
        old = _stretch(total[part])
        rows, columns = np.nonzero(new > 0)
        u = np.clip(_stretch(uv[0][part])[rows, columns] - 0.5, 0, width - 1.001)
        v = np.clip(_stretch(uv[1][part])[rows, columns] - 0.5, 0, height - 1.001)
        x, y = u.astype(np.int32), v.astype(np.int32)
        fx, fy = (u - x)[:, None], (v - y)[:, None]
        colour = ((image[y, x] * (1 - fx) + image[y, x + 1] * fx) * (1 - fy)
                  + (image[y + 1, x] * (1 - fx) + image[y + 1, x + 1] * fx) * fy)
        out = (((u - centre[0]) ** 2 + (v - centre[1]) ** 2) / (centre @ centre))[:, None]
        colour = colour * gain * np.exp(-(falloff[0] + falloff[1] * out) * out)
        if lit is not None:
            colour = colour * _stretch(lit[part])[rows, columns][:, None]
        colour = _ease(colour)
        share = new[rows, columns]
        share = (share / (share + old[rows, columns]))[:, None]
        at = (rows + (top + r) * STEP, columns + (left + c) * STEP)
        before = mosaic[at].astype(np.float32)
        mosaic[at] = (before + (colour - before) * share + 0.5).astype(np.uint8)

    list(pool.map(on_card if painter else draw, corners))


def _fill_hidden(mosaic, ground, unseen, around: int) -> list[tuple[int, int, np.ndarray]]:
    """Ground that no photo can see (it is beside a building, on the side away from the flight)
    takes the colour of the nearest ground that can be seen, instead of a copy of the roof.
    Returns (top row, left column, which pixels) for every place filled."""
    made = []
    around = max(around, 3)
    low = ground < ndimage.maximum_filter(ground, 2 * around + 1) - 1.5  # well below a neighbour
    # A strip half a metre wide along an edge is left as drawn: filling it paints a grey smear.
    wide = max(around // 4, 1)
    hidden = ndimage.binary_opening(unseen & low, structure=np.ones((wide, wide)))
    labels, count = ndimage.label(hidden)
    for number, box in enumerate(ndimage.find_objects(labels), 1):
        top, left = (max(part.start - around, 0) for part in box)
        bottom, right = (min(part.stop + around, size - 1) for part, size in zip(box, ground.shape))
        nodes = slice(top, bottom + 1), slice(left, right + 1)
        pixels = slice(top * STEP, bottom * STEP), slice(left * STEP, right * STEP)
        patch = np.array(mosaic[pixels])
        # Reach a little past the hidden nodes to take the pale rim with it, but not up a roof.
        fill = ((_stretch((labels[nodes] == number).astype(np.float32)) > 0.1)
                & (_stretch(low[nodes].astype(np.float32)) > 0.5))
        level = float(np.median(ground[nodes][labels[nodes] == number]))
        usable = (~hidden[nodes] & (ground[nodes] < level + 1.0)).astype(np.float32)
        usable = (_stretch(usable) > 0.99) & patch.any(axis=-1)
        if not fill.any() or not usable.any():
            continue
        brightness = patch.astype(np.float32).mean(axis=-1)
        # Hidden ground is mostly in shade: pale pixels nearby (a gutter, a kerb) would streak it.
        usable &= brightness <= np.percentile(brightness[usable], 60)
        near = ndimage.distance_transform_edt(~usable, return_distances=False, return_indices=True)
        filled = patch[tuple(near)].astype(np.float32)
        filled = ndimage.gaussian_filter(filled, (20, 20, 0))  # soften the streaks
        patch[fill] = (filled[fill] + 0.5).astype(np.uint8)
        mosaic[pixels] = patch
        made.append((top * STEP, left * STEP, fill))
    return made


def _save_filled(path: Path, filled, corner, cell: float, epsg: int | str | None, shown: bool) -> None:
    """Keep the outlines of the filled ground, along the pixels' own edges."""
    features = []
    for top, left, fill in filled:
        tall, wide = fill.shape
        mask = gdal.GetDriverByName("MEM").Create("", wide, tall, 1, gdal.GDT_Byte)
        mask.SetGeoTransform((corner[0] + left * cell, cell, 0, corner[1] - top * cell, 0, -cell))
        band = mask.GetRasterBand(1)
        band.WriteArray(fill.astype(np.uint8))
        source = ogr.GetDriverByName("MEM").CreateDataSource("")
        layer = source.CreateLayer("filled", None, ogr.wkbPolygon)
        gdal.Polygonize(band, band, layer, -1)
        for feature in layer:
            shape = json.loads(feature.GetGeometryRef().ExportToJson(["COORDINATE_PRECISION=6"]))
            features.append({"type": "Feature", "geometry": shape, "properties": {
                "made": "filled ground", "shown": "filled" if shown else "transparent"}})
    if not features:
        path.unlink(missing_ok=True)
        return
    data = {"type": "FeatureCollection", "features": features}
    if epsg:
        data["crs"] = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"}}
    path.write_text(json.dumps(data), encoding="utf-8")


def _save_mosaic(path: Path, mosaic, covered, corner, cell: float, wkt: str, progress,
                 clear=(), inside=()) -> None:
    """clear: places left transparent, as _fill_hidden gives them. inside: outlines, (n, 2)
    in project coordinates; when there are any, only what is within them is drawn."""
    shapes = [(p - corner) * (1, -1) / cell for p in inside]
    height, width = mosaic.shape[:2]
    gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, 4, gdal.GDT_Byte,
        ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2", "NUM_THREADS=ALL_CPUS",
         "BIGTIFF=IF_SAFER", "PHOTOMETRIC=RGB", "ALPHA=YES", "TFW=YES"])
    ds.SetGeoTransform((corner[0], cell, 0, corner[1], 0, -cell))
    ds.SetProjection(wkt)
    seen = covered.astype(np.float32)
    rows = 1024 // STEP
    for r in range(0, seen.shape[0] - 1, rows):
        alpha = ((_stretch(seen[r:r + rows + 1]) >= 0.5) * np.uint8(255))
        top = r * STEP
        for first, left, fill in clear:
            a, b = max(first, top), min(first + len(fill), top + len(alpha))
            if a < b:
                alpha[a - top:b - top, left:left + fill.shape[1]][fill[a - first:b - first]] = 0
        if shapes:
            within = Image.new("1", (alpha.shape[1], len(alpha)))
            for shape in shapes:
                ImageDraw.Draw(within).polygon([tuple(xy) for xy in shape - (0, top)], fill=1)
            alpha = alpha * np.asarray(within, np.uint8)
        for band in range(3):
            ds.GetRasterBand(band + 1).WriteArray(
                np.where(alpha, mosaic[top:top + len(alpha), :, band], 0).astype(np.uint8), 0, top)
        ds.GetRasterBand(4).WriteArray(alpha, 0, top)
        progress(0.7 * (top + len(alpha)) / height)
    levels = [2 ** i for i in range(1, 9) if max(width, height) / 2 ** i >= 256]
    ds.BuildOverviews("AVERAGE", levels,
                      callback=lambda f, *_: progress(0.7 + 0.3 * f) or 1)
    ds = None


def _save_surface(path: Path, surface, area, west: float, north: float, wide: float, tall: float,
                  origin: np.ndarray, unit: float, wkt: str, project=None) -> None:
    """The surface model at the surface's own cells. west, north, wide, tall: metres from the
    origin."""
    cell = surface.cell
    east = west + (np.arange(int(np.ceil(wide / cell))) + 0.5) * cell
    south = north - (np.arange(int(np.ceil(tall / cell))) + 0.5) * cell
    values = np.empty((len(south), len(east)), np.float32)
    for top in range(0, len(south), 512):  # a strip at a time, to save memory
        rows = south[top:top + 512]
        ground, trusted = surface.at(east, rows)
        if area:
            trusted &= area.contains(np.column_stack(
                [np.tile(east, len(rows)), np.repeat(rows, len(east))])).reshape(trusted.shape)
        values[top:top + len(rows)] = np.where(trusted, ground / unit + origin[2], _EMPTY)
    corner = origin[:2] + np.array([west, north]) / unit
    lines = breaklines.lines_of(project)[0] if project else []
    if lines:
        values[values == _EMPTY] = np.nan
        dem.follow(values, corner[0], corner[1], cell / unit, lines, project.crs.unit,
                   most=dem.OVER / UNITS[project.crs.unit])
        values[np.isnan(values)] = _EMPTY
    _save_grid(path, values, corner, cell / unit, wkt, _EMPTY)


def _save_grid(path: Path, values, corner, cell: float, wkt: str, nodata: float) -> None:
    h, w = values.shape
    made = path.with_suffix(".new.tif")  # a failed write leaves the last one whole
    ds = gdal.GetDriverByName("GTiff").Create(str(made), w, h, 1, gdal.GDT_Float32,
                                              ["TILED=YES", "COMPRESS=DEFLATE", "TFW=YES"])
    ds.SetGeoTransform((corner[0], cell, 0, corner[1], 0, -cell))
    ds.SetProjection(wkt)
    ds.GetRasterBand(1).SetNoDataValue(nodata)
    ds.GetRasterBand(1).WriteArray(values.astype(np.float32))
    ds = None
    _replace(made, path)
