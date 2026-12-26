"""Load point clouds and meshes for display.

Graphics cards draw in 32-bit floats, which can only resolve about half a foot
at State Plane coordinates. So a Model keeps a double-precision origin and
stores its geometry relative to that.

Mesh formats have the same limit on disk. A mesh saved with an offset carries it
in a sidecar text file, "<name>_offset.xyz", holding three numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import pointlod

CLOUD_SUFFIXES = (".las", ".laz", ".ply")
SMOOTH = "Smooth"  # the point array of averaged colours (see pointlod.smooth_colors)
MESH_SUFFIXES = (".ply", ".obj", ".stl", ".vtp")
MAX_POINTS = 200_000_000  # more than this is thinned, to fit in memory


@dataclass
class Model:
    data: object  # pyvista.PolyData, coordinates relative to origin
    origin: np.ndarray
    total_points: int
    is_mesh: bool
    rgb: str | None  # name of the colour array
    tiles: object = None  # pointlod.Tiles, for clouds read from LAS


def offset_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.stem + "_offset.xyz")


def load(path: str | Path, progress=lambda fraction, message: None) -> Model:
    if Path(path).suffix.lower() in (".las", ".laz"):
        return _load_las(Path(path), progress)
    return _load_surface(Path(path))


def _load_las(path: Path, progress) -> Model:
    """All the points, arranged in tiles for level of detail (see core.pointlod)."""
    import laspy
    import pyvista as pv

    with laspy.open(path) as reader:
        total = reader.header.point_count
        if not total:
            raise ValueError(f"{path.name} has no points")
        keep = min(total, MAX_POINTS)
        origin = np.floor(np.array(reader.header.mins, float))
        names = set(reader.header.point_format.dimension_names)
        has_rgb = {"red", "green", "blue"} <= names
        xyz = np.empty((keep, 3), np.float32)
        rgb = np.empty((keep, 3), np.uint8) if has_rgb else None
        seen = at = 0
        shift = None
        for chunk in reader.chunk_iterator(2_000_000):
            pick = slice(None)
            if keep < total:  # exactly `keep` points, spread evenly through the file
                order = np.arange(seen, seen + len(chunk), dtype=np.int64)
                pick = (order + 1) * keep // total > order * keep // total
            seen += len(chunk)
            x = np.asarray(chunk.x)[pick]
            end = at + len(x)
            xyz[at:end, 0] = x - origin[0]
            xyz[at:end, 1] = np.asarray(chunk.y)[pick] - origin[1]
            xyz[at:end, 2] = np.asarray(chunk.z)[pick] - origin[2]
            if has_rgb:
                c = np.column_stack([chunk.red[pick], chunk.green[pick], chunk.blue[pick]])
                # The standard says 16-bit, but some writers store 8-bit values.
                if shift is None:
                    shift = 8 if c.size and c.max() > 255 else 0
                rgb[at:end] = c >> shift
            at = end
            progress(0.7 * seen / total, "Reading points")
    progress(0.75, "Preparing level of detail")
    order, tiles = pointlod.build(xyz)
    xyz = xyz[order]
    cloud = pv.PolyData()
    cloud.points = xyz  # points only: cells would cost 16 bytes a point for nothing
    if has_rgb:
        rgb = rgb[order]
        pointlod.fill_blank(xyz, rgb, tiles,
                            lambda done: progress(0.8 + 0.05 * done, "Filling missing colours"))
        cloud.point_data["RGB"] = rgb
        cloud.point_data[SMOOTH] = pointlod.smooth_colors(
            xyz, rgb, tiles, lambda done: progress(0.85 + 0.15 * done, "Smoothing colours"))
    return Model(cloud, origin, total, False, "RGB" if has_rgb else None, tiles)


def _load_surface(path: Path) -> Model:
    import pyvista as pv

    data = pv.read(path)
    if not isinstance(data, pv.PolyData):
        data = data.extract_surface()
    if data.n_points == 0:
        raise ValueError(f"{path.name} has no points")
    side = offset_path(path)
    offset = np.array(side.read_text().split()[:3], float) if side.exists() else np.zeros(3)
    pts = np.asarray(data.points, float)
    shift = np.floor(pts.min(axis=0))
    if np.abs(shift).max() < 1e4:
        shift = np.zeros(3)  # already near zero
    data.points = (pts - shift).astype(np.float32)
    rgb = next((k for k in data.point_data
                if data.point_data[k].ndim == 2 and data.point_data[k].dtype == np.uint8), None)
    is_mesh = data.n_cells > data.n_verts + data.n_lines
    if is_mesh:
        return Model(data, offset + shift, data.n_points, is_mesh, rgb)
    order, tiles = pointlod.build(np.asarray(data.points, np.float32))
    cloud = pv.PolyData()
    cloud.points = np.asarray(data.points, np.float32)[order]
    if rgb:
        colours = np.ascontiguousarray(data.point_data[rgb][order])
        pointlod.fill_blank(np.asarray(cloud.points), colours, tiles)
        cloud.point_data[rgb] = colours
        cloud.point_data[SMOOTH] = pointlod.smooth_colors(
            np.asarray(cloud.points), colours, tiles)
    return Model(cloud, offset + shift, data.n_points, is_mesh, rgb, tiles)
