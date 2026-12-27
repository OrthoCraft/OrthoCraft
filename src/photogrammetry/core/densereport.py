"""What the quality report says about the dense point cloud.

Reading millions of points takes a few seconds, so the figures are kept beside the cloud
and worked out again only when the cloud or the surveyed points change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import laspy
import numpy as np

from .denoise import raw_path, removed_path
from .heights import CloudHeights
from .project import ROLE_CHECK, ROLE_CONTROL, UNITS, Project

BLOCK = 0.6  # metres: the square counted as covered if it holds any point


@dataclass
class DenseReport:
    points: int
    area: float  # square project units with points in them
    removed: int | None  # noise points taken out; None if it can't be told
    finished: str  # ISO time the cloud was made
    seconds: float | None
    density: np.ndarray  # points per square unit in each block, row 0 to the south
    extent: tuple[float, float, float, float]  # west, east, south, north
    heights: dict[str, float | None]  # cloud height at each surveyed point

    @property
    def mean_density(self) -> float:
        return self.points / self.area if self.area else 0.0

    @property
    def spacing(self) -> float:
        return float(np.sqrt(self.area / self.points)) if self.points else 0.0


def surveyed(project: Project) -> list:
    return [p for p in project.points
            if p.role in (ROLE_CONTROL, ROLE_CHECK) and p.z is not None]


def sample_raster(path: str | Path, points: list) -> list:
    """(point, the raster's value where it stands, or None) for each point."""
    from osgeo import gdal

    data = gdal.Open(str(path))
    if data is None:
        return []
    west, dx, _, north, _, dy = data.GetGeoTransform()
    band = data.GetRasterBand(1)
    empty = band.GetNoDataValue()
    out = []
    for p in points:
        col, row = int((p.e - west) // dx), int((p.n - north) // dy)
        value = None
        if 0 <= col < data.RasterXSize and 0 <= row < data.RasterYSize:
            value = float(band.ReadAsArray(col, row, 1, 1)[0, 0])
            if value == empty or not np.isfinite(value):
                value = None
        out.append((p, value))
    return out


def cloud_of(project: Project) -> Path | None:
    path = project.products.dense
    return Path(path) if path and Path(path).exists() else None


def read(project: Project, progress=lambda f: None) -> DenseReport | None:
    cloud = cloud_of(project)
    if cloud is None:
        return None
    wanted = surveyed(project)
    stat = cloud.stat()
    from . import classes  # it imports this module

    stamp = json.dumps([stat.st_size, stat.st_mtime_ns, project.crs.unit, classes.version(cloud),
                        [[p.name, p.e, p.n] for p in wanted]])
    cache = cloud.with_name("dense_report.npz")
    found = None
    try:
        with np.load(cache) as saved:
            if str(saved["stamp"]) == stamp:
                found = (json.loads(str(saved["figures"])), saved["density"])
    except (OSError, KeyError, ValueError):
        pass
    if found is None:
        found = _measure(cloud, project.crs.unit, wanted, progress)
        try:
            np.savez_compressed(cache, stamp=stamp, figures=json.dumps(found[0]),
                                density=found[1])
        except OSError:
            pass  # a read-only folder: measured again next time
    figures, density = found
    raw = raw_path(cloud)
    removed = None
    if project.settings.get("dense_used", {}).get("noise") == "off":
        removed = 0
    elif removed_path(cloud).exists():
        removed = json.loads(removed_path(cloud).read_text())
    elif raw.exists():  # a cloud made when the unfiltered points were kept
        with laspy.open(raw) as reader:
            removed = max(reader.header.point_count - figures["points"], 0)
    run = project.settings.get("dense_run", {})
    made = raw if raw.exists() else cloud  # filtering again rewrites only the cloud
    finished = run.get("finished") or datetime.fromtimestamp(made.stat().st_mtime).isoformat()
    return DenseReport(figures["points"], figures["area"], removed, finished, run.get("seconds"),
                       density, tuple(figures["extent"]), figures["heights"])


def _measure(cloud: Path, unit: str, wanted: list, progress) -> tuple[dict, np.ndarray]:
    grid = CloudHeights(cloud, unit, progress)
    heights = {p.name: grid.sample(p.e, p.n) for p in wanted}
    k = max(int(round(BLOCK / UNITS[unit] / grid.cell)), 1)
    rows, cols = (-(-n // k) * k for n in grid.count.shape)
    padded = np.zeros((rows, cols), np.int64)
    padded[:grid.count.shape[0], :grid.count.shape[1]] = grid.count
    blocks = padded.reshape(rows // k, k, cols // k, k).sum((1, 3))
    side = grid.cell * k
    west, south = float(grid.low[0]), float(grid.low[1])
    figures = {"points": int(blocks.sum()), "area": float((blocks > 0).sum() * side ** 2),
               "extent": [west, west + blocks.shape[1] * side, south,
                          south + blocks.shape[0] * side],
               "heights": heights}
    return figures, (blocks / side ** 2).astype(np.float32)


def height_rows(project: Project, report: DenseReport) -> list:
    """(point, cloud height or None, cloud minus surveyed or None), control first."""
    out = []
    for p in sorted(surveyed(project), key=lambda p: p.role != ROLE_CONTROL):
        z = report.heights.get(p.name)
        out.append((p, z, None if z is None or not p.uses_height else z - p.z))
    return out


def rms(rows: list, role: str) -> tuple[int, float] | None:
    d = [x for p, _, x in rows if p.role == role and x is not None]
    return (len(d), float(np.sqrt(np.mean(np.square(d))))) if d else None
