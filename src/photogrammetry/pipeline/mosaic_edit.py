"""Redraw part of the orthomosaic from a photo the user picks.

The area is drawn onto the same surface the mosaic was made with (its DSM), its
colour is matched to what surrounds it, the join is routed where the two pictures
look alike, and the pixels that were there are kept so the edit can be undone.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr
from PIL import Image
from scipy import ndimage

from ..core.crs import definition
from ..core.project import UNITS, Project
from . import genfill, ortho, splatfill

gdal.UseExceptions()

SEAM = 1.0  # metres past the outline in which the join may run
FEATHER = 3  # pixels
LARGEST = 36_000_000  # pixels in one edit
EDITS = "mosaic_edits"  # folder beside the orthomosaic with what each edit replaced
GENERATED = "generated_areas.geojson"  # outlines of what generative fill made up
FILLED = "filled_ground.geojson"  # outlines of ground no photo could see: see ortho._fill_hidden
WIDEST = 3000  # pixels: generative fill turns to mush beyond this
CONTEXT = 2  # how much wider than the area the model looks


@dataclass
class Choice:
    camera: int
    name: str
    path: str
    tilt: float  # degrees from straight down at the middle of the area


@dataclass
class Patch:
    window: tuple[int, int, int, int]  # column, row, width, height in the orthomosaic
    rgba: np.ndarray  # the window as it would be, with the edit
    extent: tuple[float, float, float, float]  # west, south, east, north
    inside: np.ndarray  # pixels taken from the photo
    name: str
    filled: np.ndarray | None = None  # world (e, n) outline, when the pixels are generated


class Mosaic:
    def __init__(self, project: Project):
        products = project.products
        surface = products.dsm or products.sparse_dsm
        if not products.orthomosaic or not Path(products.orthomosaic).exists():
            raise ValueError("Run Orthomosaic first.")
        if not surface or not Path(surface).exists():
            raise ValueError("The orthomosaic's surface model is missing. Run Orthomosaic again.")
        if not project.results.model:
            raise ValueError("Run Calibration first.")
        self.path = Path(products.orthomosaic)
        self.cameras = ortho._cameras(project)
        if not self.cameras:
            raise ValueError("The calibrated photos can't be found. Use Relink Photos on the "
                             "Photos page.")
        self.unit = UNITS[project.crs.unit]
        self.epsg = definition(project.crs)
        self.origin = np.array(project.results.model["origin"])
        ds = gdal.Open(str(self.path))
        self.gt = ds.GetGeoTransform()
        self.width, self.height = ds.RasterXSize, ds.RasterYSize
        if ds.RasterCount < 4:
            raise ValueError("Only the app's own orthomosaic can be edited.")
        ds = None

        grid = gdal.Open(str(surface))
        self.grid_gt = grid.GetGeoTransform()
        heights = grid.GetRasterBand(1).ReadAsArray().astype(np.float32)
        nodata = grid.GetRasterBand(1).GetNoDataValue()
        grid = None
        empty = heights == np.float32(nodata) if nodata is not None else np.isnan(heights)
        if empty.all():
            raise ValueError("The surface model is empty.")
        if empty.any():
            heights = heights[tuple(ndimage.distance_transform_edt(
                empty, return_distances=False, return_indices=True))]
        self.heights = heights

    # Geometry ------------------------------------------------------------

    @property
    def cell(self) -> float:
        return self.gt[1]

    def _pixels(self, outline) -> np.ndarray:
        """World corners as (column, row) in the orthomosaic."""
        at = np.asarray(outline, float)[:, :2]
        return np.column_stack([(at[:, 0] - self.gt[0]) / self.gt[1],
                                (at[:, 1] - self.gt[3]) / self.gt[5]])

    def _ground(self, east: np.ndarray, north: np.ndarray) -> np.ndarray:
        """Surface heights (project unit) at every (north, east)."""
        gt = self.grid_gt
        rows, columns = np.meshgrid((north - gt[3]) / gt[5] - 0.5, (east - gt[0]) / gt[1] - 0.5,
                                    indexing="ij")
        return ndimage.map_coordinates(self.heights, [rows, columns], order=1, mode="nearest")

    def level(self, outline) -> float:
        """The height of the surface along the outline: what "flat" drawing uses."""
        at = np.asarray(outline, float)[:, :2]
        t = np.linspace(0, 1, 50)[:, None]
        along = np.concatenate([a + (b - a) * t for a, b in zip(at, np.roll(at, -1, axis=0))])
        gt = self.grid_gt
        heights = ndimage.map_coordinates(
            self.heights, [(along[:, 1] - gt[3]) / gt[5] - 0.5, (along[:, 0] - gt[0]) / gt[1] - 0.5],
            order=1, mode="nearest")
        return float(np.percentile(heights, 25))

    def _project(self, camera, east, north, level: float | None = None):
        """Pixel positions in one photo of the ground at every (north, east), and
        which of them it sees. level draws on a flat plane at that height instead."""
        _, _, R, C, lens = camera
        E, N = np.meshgrid((east - self.origin[0]) * self.unit, (north - self.origin[1]) * self.unit)
        surface = self._ground(east, north) if level is None else np.full(E.shape, level)
        height = (surface - self.origin[2]) * self.unit
        at = np.stack([E - C[0], N - C[1], height - C[2]], axis=-1) @ R.T
        depth = at[..., 2]
        safe = np.where(depth > 0.1, depth, 0.1)
        x, y = at[..., 0] / safe, at[..., 1] / safe
        fx, fy, cx, cy, k1, k2, p1, p2 = lens[:8]
        k3 = lens[8] if len(lens) > 8 else 0.0
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        u = fx * (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx
        v = fy * (y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy
        width, tall = 2 * lens[2], 2 * lens[3]
        seen = ((depth > 0.1) & (np.hypot(x, y) < 1.2) & (u >= 0) & (u < width - 1)
                & (v >= 0) & (v < tall - 1))
        return u, v, seen

    def choices(self, outline, flat: bool = False) -> list[Choice]:
        """Photos that see the whole area, the most nearly straight down first."""
        at = np.asarray(outline, float)[:, :2]
        low, high = at.min(0), at.max(0)
        east, north = np.linspace(low[0], high[0], 60), np.linspace(high[1], low[1], 60)
        corners = np.column_stack([(at[:, 0] - low[0]), (high[1] - at[:, 1])])
        corners *= 60 / np.maximum(high - low, 1e-9)
        within = _fill(corners, (60, 60))
        if not within.any():
            within[:] = True
        middle = (low + high) / 2
        plane = self.level(outline) if flat else None
        level = plane if flat else float(self._ground(middle[:1], middle[1:])[0, 0])
        found = []
        for i, camera in enumerate(self.cameras):
            if self._project(camera, east, north, plane)[2][within].mean() < 0.999:
                continue
            C = camera[3] / self.unit + self.origin
            across = math.hypot(C[0] - middle[0], C[1] - middle[1])
            tilt = math.degrees(math.atan2(across, max(C[2] - level, 1e-6)))
            found.append(Choice(i, camera[1], camera[0], tilt))
        return sorted(found, key=lambda c: c.tilt)

    def window(self, outline) -> tuple[int, int, int, int]:
        """The pixels an edit of this area touches: column, row, width, height."""
        at = self._pixels(outline)
        pad = self._margin() + 8
        low = np.floor(at.min(0) - pad).astype(int)
        high = np.ceil(at.max(0) + pad).astype(int)
        column, row = max(low[0], 0), max(low[1], 0)
        width, height = min(high[0], self.width) - column, min(high[1], self.height) - row
        if width <= 0 or height <= 0:
            raise ValueError("The area is outside the orthomosaic.")
        if width * height > LARGEST:
            raise ValueError("That area is too large for one edit. Draw a smaller one.")
        return int(column), int(row), int(width), int(height)

    def _margin(self) -> int:
        return int(min(max(SEAM / (self.cell * self.unit), 8), 150))

    def draw(self, choice: Choice, window, step: int = 1, level: float | None = None):
        """The photo laid over a window of the mosaic: (rgb, seen), every step pixels."""
        column, row, width, height = window
        camera = self.cameras[choice.camera]
        nodes = 8  # output pixels between exactly projected positions
        xs = column + np.arange(width // (nodes * step) + 2) * nodes * step
        ys = row + np.arange(height // (nodes * step) + 2) * nodes * step
        u, v, seen = self._project(camera, self.gt[0] + xs * self.gt[1],
                                   self.gt[3] + ys * self.gt[5], level)
        out_w, out_h = max(width // step, 1), max(height // step, 1)
        # Where each output pixel centre falls between the nodes.
        across = (np.arange(out_w) + 0.5) / nodes
        down = (np.arange(out_h) + 0.5) / nodes
        rows, columns = np.meshgrid(down, across, indexing="ij")

        def spread(values):
            return ndimage.map_coordinates(values, [rows, columns], order=1, mode="nearest")

        u, v = spread(u), spread(v)
        seen = spread(seen.astype(np.float32)) > 0.999
        with Image.open(camera[0]) as picture:
            full = picture.width
            if step > 1:
                picture.draft("RGB", (picture.width // step, picture.height // step))
            image = np.asarray(picture.convert("RGB"))
        shrink = image.shape[1] / full
        rgb = np.zeros((out_h, out_w, 3), np.float32)
        for band in range(3):
            rgb[..., band] = ndimage.map_coordinates(
                image[..., band], [v * shrink - 0.5, u * shrink - 0.5], np.float32, order=1,
                mode="nearest")
        return rgb, seen

    def read(self, window, step: int = 1) -> np.ndarray:
        """The mosaic's own (h, w, 4) pixels over a window."""
        column, row, width, height = window
        ds = gdal.Open(str(self.path))
        out = max(width // step, 1), max(height // step, 1)
        rgba = np.dstack([ds.GetRasterBand(b).ReadAsArray(column, row, width, height, *out)
                          for b in (1, 2, 3, 4)])
        ds = None
        return rgba

    def extent(self, window) -> tuple[float, float, float, float]:
        column, row, width, height = window
        gt = self.gt
        return (gt[0] + column * gt[1], gt[3] + (row + height) * gt[5],
                gt[0] + (column + width) * gt[1], gt[3] + row * gt[5])

    # Editing -------------------------------------------------------------

    def preview(self, outline, choice: Choice, flat: bool = False) -> Patch:
        """What the area would look like drawn from this photo. Nothing is saved."""
        window = self.window(outline)
        base = self.read(window)
        rgb, seen = self.draw(choice, window, level=self.level(outline) if flat else None)
        corners = self._pixels(outline) - window[:2]
        inside = _fill(corners, base.shape[:2])
        if not inside.any():
            raise ValueError("The area is too small.")
        if seen[inside].mean() < 0.99:
            raise ValueError("That photo doesn't cover the whole area.")
        result, used = blend(base, rgb, seen, inside, self._margin())
        return Patch(window, result, self.extent(window), used, choice.name)

    def fill(self, outline) -> Patch:
        """What the area would look like with generative fill. Nothing is saved."""
        window = self.window(outline)
        at = self._pixels(outline)
        size = float(np.ptp(at, axis=0).max())
        if size > WIDEST:
            raise ValueError("That area is too large to fill. Draw a smaller one.")
        # The model sees a square wider than the area.
        side = int(max(CONTEXT * size, genfill.SIDE))
        middle = (at.min(0) + at.max(0)) / 2
        column = int(np.clip(middle[0] - side / 2, 0, max(self.width - side, 0)))
        row = int(np.clip(middle[1] - side / 2, 0, max(self.height - side, 0)))
        around = column, row, min(side, self.width - column), min(side, self.height - row)
        base = self.read(around)
        inside = _fill(at - around[:2], base.shape[:2])
        if not inside.any():
            raise ValueError("The area is too small.")
        # Repaint a rim past the outline too: edges and shadow left just outside a
        # tight outline would otherwise be carried straight back in.
        rim = self._rim(size)
        away = ndimage.distance_transform_edt(~inside)
        covered = base[..., 3] > 0
        painted = genfill.inpaint(base[..., :3], (away <= rim) | ~covered)
        weight = np.clip((rim - away) / (0.4 * rim), 0, 1)
        weight = np.where(covered, weight, inside)[..., None]
        out = base.copy()
        out[..., :3] = np.clip(base[..., :3] * (1 - weight) + painted * weight + 0.5,
                               0, 255).astype(np.uint8)
        out[..., 3] = np.where(inside, 255, base[..., 3])
        made = inside | (weight[..., 0] > 0)
        x, y = window[0] - around[0], window[1] - around[1]
        part = (slice(y, y + window[3]), slice(x, x + window[2]))
        return Patch(window, out[part], self.extent(window), made[part], "Generative fill",
                     _grown(outline, rim * self.cell))

    def splat(self, outline, cloud: str | Path, work_folder: Path, progress,
              scale: float = splatfill.SCALE, steps: int = splatfill.STEPS) -> Patch:
        """What the area would look like drawn from a splat of it. Nothing is saved.

        cloud: the dense cloud; work_folder: the calibration's; scale: the photo size the splat
        learns from; steps: how long it trains."""
        window = self.window(outline)
        column, row = window[:2]
        base = self.read(window)
        inside = _fill(self._pixels(outline) - window[:2], base.shape[:2])
        if not inside.any():
            raise ValueError("The area is too small.")
        # the outline and the margin the join may run in: nothing else is trained
        near = ndimage.distance_transform_edt(~inside) <= self._margin()
        rgb = splatfill.draw(
            self.cameras, Path(cloud), work_folder, self.origin, self.unit,
            (self.gt[0] + column * self.gt[1] - self.origin[0]) * self.unit,
            (self.gt[3] + row * self.gt[5] - self.origin[1]) * self.unit,
            self.cell * self.unit, near, progress, scale, steps)
        # Colours are right however see-through the splat is: only black holds nothing.
        seen = rgb.max(axis=2) > 12
        if seen[inside].mean() < 0.9:
            raise ValueError("The dense cloud doesn't cover that area well enough.")
        result, used = blend(base, rgb, seen, inside, self._margin())
        return Patch(window, result, self.extent(window), used, "Splat fill")

    def _rim(self, size: float) -> float:
        """Pixels repainted beyond an outline `size` pixels across."""
        return float(min(max(0.08 * size, 6), self._margin()))

    def filled(self) -> list[np.ndarray]:
        """Outlines of the generated areas now in the orthomosaic."""
        found = []
        for kept in _kept(self.path.parent):
            with np.load(kept) as data:
                if "filled" in data:
                    found.append(data["filled"])
        return found

    def _record(self) -> None:
        """Keep a file of generated areas that other programs can open."""
        target = self.path.parent / GENERATED
        areas = self.filled()
        if not areas:
            target.unlink(missing_ok=True)
            return
        data = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"made": "generative fill"},
             "geometry": {"type": "Polygon",
                          "coordinates": [[*a.tolist(), a[0].tolist()]]}} for a in areas]}
        epsg = getattr(self, "epsg", None)
        if epsg:
            data["crs"] = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"}}
        target.write_text(json.dumps(data), encoding="utf-8")

    def apply(self, patch: Patch) -> None:
        """Write a previewed edit into the orthomosaic, keeping what it replaces."""
        folder = self.path.parent / EDITS
        folder.mkdir(exist_ok=True)
        kept = _kept(self.path.parent)
        number = int(kept[-1].stem) + 1 if kept else 1
        extra = {} if patch.filled is None else {"filled": patch.filled}
        np.savez_compressed(folder / f"{number:04d}.npz", window=np.array(patch.window),
                            rgba=self.read(patch.window), **extra)
        self._write(patch.window, patch.rgba)
        self._record()

    def edits(self) -> int:
        return len(_kept(self.path.parent))

    def undo(self) -> bool:
        """Put back what the last edit replaced."""
        kept = _kept(self.path.parent)
        if not kept:
            return False
        with np.load(kept[-1]) as data:
            self._write(tuple(int(v) for v in data["window"]), data["rgba"])
        kept[-1].unlink()
        self._record()
        return True

    def _write(self, window, rgba: np.ndarray) -> None:
        column, row, width, height = window
        try:
            ds = gdal.Open(str(self.path), gdal.GA_Update)
        except RuntimeError as exc:
            raise ValueError(f"{self.path.name} can't be changed. Close it in other programs "
                             "and try again.") from exc
        for i in range(4):
            band = ds.GetRasterBand(i + 1)
            band.WriteArray(rgba[..., i], column, row)
        ds.FlushCache()
        for i in range(4):
            band = ds.GetRasterBand(i + 1)
            for level in range(band.GetOverviewCount()):
                _refresh(band, band.GetOverview(level), window)
        ds = None


def forget(folder: Path) -> None:
    """A new orthomosaic replaces the old one and whatever had been edited in it."""
    shutil.rmtree(folder / EDITS, ignore_errors=True)
    (folder / GENERATED).unlink(missing_ok=True)
    (folder / FILLED).unlink(missing_ok=True)


def _grown(outline, distance: float) -> np.ndarray:
    """The outline moved outward by a distance, so the record covers all that changed."""
    corners = [(float(p[0]), float(p[1])) for p in np.asarray(outline)]
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in [*corners, corners[0]]:
        ring.AddPoint_2D(x, y)
    shape = ogr.Geometry(ogr.wkbPolygon)
    shape.AddGeometry(ring)
    grown = shape.Buffer(distance, 4)
    if grown.GetGeometryName() != "POLYGON":
        grown = grown.ConvexHull()
    return np.array(grown.GetGeometryRef(0).GetPoints())[:-1, :2]


def _kept(folder: Path) -> list[Path]:
    """What each edit replaced, oldest first."""
    edits = folder / EDITS
    return sorted(edits.glob("*.npz"), key=lambda p: int(p.stem)) if edits.is_dir() else []


def _refresh(band, small, window) -> None:
    """Make an overview agree with its band again over a window."""
    column, row, width, height = window
    fx, fy = band.XSize / small.XSize, band.YSize / small.YSize
    left, top = int(column / fx), int(row / fy)
    right = min(int(math.ceil((column + width) / fx)), small.XSize)
    bottom = min(int(math.ceil((row + height) / fy)), small.YSize)
    if right <= left or bottom <= top:
        return
    x, y = int(left * fx), int(top * fy)
    w = min(int(math.ceil(right * fx)), band.XSize) - x
    h = min(int(math.ceil(bottom * fy)), band.YSize) - y
    # Read at full size: asking GDAL for a smaller copy would hand back the old overview.
    values = Image.fromarray(band.ReadAsArray(x, y, w, h))
    box = (left * fx - x, top * fy - y, min(right * fx - x, w), min(bottom * fy - y, h))
    small.WriteArray(np.asarray(values.resize((right - left, bottom - top), Image.BOX, box)),
                     left, top)


def _fill(corners: np.ndarray, shape) -> np.ndarray:
    """Which pixel centres lie inside a polygon of (column, row) corners."""
    rows, columns = shape
    inside = np.zeros(shape, bool)
    x = np.arange(columns) + 0.5
    for r in range(rows):
        y = r + 0.5
        cross = []
        for (x1, y1), (x2, y2) in zip(corners, np.roll(corners, -1, axis=0)):
            if (y1 > y) != (y2 > y):
                cross.append((x2 - x1) * (y - y1) / (y2 - y1) + x1)
        for a, b in zip(sorted(cross)[::2], sorted(cross)[1::2]):
            inside[r] |= (x >= a) & (x < b)
    return inside


def blend(base: np.ndarray, photo: np.ndarray, seen: np.ndarray, inside: np.ndarray,
          margin: int) -> tuple[np.ndarray, np.ndarray]:
    """Lay the photo into the (h, w, 4) mosaic pixels over `inside`.

    Its colour is matched to the ring around the area, the join is routed through
    the margin outside the outline where the two look alike, what difference is
    left there is faded into the area, and the join is feathered. Returns the new
    pixels and which of them came from the photo."""
    old = base[..., :3].astype(np.float32)
    covered = base[..., 3] > 0
    reach = ndimage.distance_transform_edt(~inside)
    band = (reach > 0) & (reach <= margin) & seen
    both = band & covered

    new = photo.astype(np.float32)
    if both.sum() >= 50:  # one factor per colour, from the middle of the ring's ratios
        gain = np.median((old[both] + 4) / (new[both] + 4), axis=0)
        new = new * np.clip(gain, 0.6, 1.6)

    region = inside.copy()
    if both.any():
        differ = ndimage.gaussian_filter(np.abs(new - old).mean(axis=-1), 2)
        # Flooding from both sides meets on the highest ground: where they differ least.
        height = np.clip(255 - 4 * differ, 0, 255).astype(np.uint8)
        markers = np.zeros(inside.shape, np.int8)
        markers[~band | ~covered] = 2
        markers[inside] = 1
        markers[~seen & ~inside] = 2
        region = ndimage.watershed_ift(height, markers) == 1
        region |= inside
    region &= seen

    edge = region & ~ndimage.binary_erosion(region, iterations=2) & covered
    if edge.any():
        difference = np.clip(old - new, -40, 40) * edge[..., None]
        new = new + _spread(difference, edge, margin)

    depth = ndimage.distance_transform_edt(region)
    weight = np.clip(depth / FEATHER, 0, 1)
    weight = np.where(covered, weight, region.astype(np.float32))[..., None]
    out = base.copy()
    out[..., :3] = np.clip(old * (1 - weight) + new * weight + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = np.where(region, 255, base[..., 3])
    return out, region


def _spread(difference: np.ndarray, known: np.ndarray, margin: int) -> np.ndarray:
    """Carry the colour difference at the join inward, fading with distance."""
    shrink = max(max(known.shape) // 400, 1)
    size = [int(math.ceil(n / shrink)) * shrink for n in known.shape]
    pad = [(0, size[0] - known.shape[0]), (0, size[1] - known.shape[1])]

    def small(a):
        a = np.pad(a, pad)
        return a.reshape(size[0] // shrink, shrink, size[1] // shrink, shrink).mean(axis=(1, 3))

    weight = small(known.astype(np.float32))
    values = [small(difference[..., b]) for b in range(3)]
    total, field = np.zeros_like(weight), [np.zeros_like(weight) for _ in range(3)]
    # Near the join the closest differences count; further in, broader averages.
    for sigma in (3.0, 12.0, 48.0):
        near = ndimage.gaussian_filter(weight, sigma)
        have = (near > 1e-6) & (total == 0)
        for b in range(3):
            field[b][have] = ndimage.gaussian_filter(values[b], sigma)[have] / near[have]
        total[have] = 1
    away = ndimage.distance_transform_edt(weight == 0) * shrink
    fade = np.exp(-away / max(4 * margin, 1))
    rows, columns = np.meshgrid((np.arange(known.shape[0]) + 0.5) / shrink - 0.5,
                                (np.arange(known.shape[1]) + 0.5) / shrink - 0.5, indexing="ij")
    return np.dstack([ndimage.map_coordinates(ndimage.gaussian_filter(f * fade, 1),
                                              [rows, columns], order=1, mode="nearest")
                      for f in field]).astype(np.float32)
