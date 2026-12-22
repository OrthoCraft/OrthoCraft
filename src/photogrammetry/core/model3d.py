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

CLOUD_SUFFIXES = (".las", ".laz", ".ply")
MESH_SUFFIXES = (".ply", ".obj", ".stl", ".vtp")
MAX_DISPLAY_POINTS = 8_000_000


@dataclass
class Model:
    data: object  # pyvista.PolyData, coordinates relative to origin
    origin: np.ndarray
    total_points: int
    is_mesh: bool
    rgb: str | None  # name of the colour array


def offset_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.stem + "_offset.xyz")


def load(path: str | Path) -> Model:
    if Path(path).suffix.lower() in (".las", ".laz"):
        return _load_las(Path(path))
    return _load_surface(Path(path))


def _load_las(path: Path) -> Model:
    import laspy
    import pyvista as pv

    with laspy.open(path) as reader:
        total = reader.header.point_count
        step = max(1, -(-total // MAX_DISPLAY_POINTS))
        origin = np.floor(np.array(reader.header.mins, float))
        names = set(reader.header.point_format.dimension_names)
        has_rgb = {"red", "green", "blue"} <= names
        xyz, rgb, seen = [], [], 0
        for chunk in reader.chunk_iterator(2_000_000):
            pick = slice((-seen) % step, None, step)
            seen += len(chunk)
            xyz.append(np.column_stack([np.asarray(chunk.x)[pick], np.asarray(chunk.y)[pick],
                                        np.asarray(chunk.z)[pick]]) - origin)
            if has_rgb:
                rgb.append(np.column_stack([chunk.red[pick], chunk.green[pick], chunk.blue[pick]]))
    if not total:
        raise ValueError(f"{path.name} has no points")
    cloud = pv.PolyData(np.concatenate(xyz).astype(np.float32))
    if has_rgb:
        c = np.concatenate(rgb)
        # The standard says 16-bit, but some writers store 8-bit values.
        cloud["RGB"] = (c >> 8 if c.max() > 255 else c).astype(np.uint8)
    return Model(cloud, origin, total, False, "RGB" if has_rgb else None)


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
    return Model(data, offset + shift, data.n_points, is_mesh, rgb)
