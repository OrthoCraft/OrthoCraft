"""Load point clouds and meshes for display.

Graphics cards draw in 32-bit floats, which can only resolve about half a foot
at State Plane coordinates. So a Model keeps a double-precision origin and
stores its geometry relative to that.

Mesh formats have the same limit on disk. A mesh saved with an offset carries it
in a sidecar text file, "<name>_offset.xyz", holding three numbers.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import classes, pointlod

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
    cls: np.ndarray | None = None  # class of each point, if the cloud is classified
    intensity: np.ndarray | None = None  # 0 to 255, for LiDAR points
    order: np.ndarray | None = None  # where each point is in the file, if all were read
    saved_mtime: float = 0.0  # of the classes file, when this program wrote it from here
    widths: tuple | None = None  # pointlod.widths, worked out by the viewer
    match: np.ndarray | None = None  # pipeline.photomatch scores, in the points' order


def _saved_classes(path: Path, total: int) -> np.ndarray | None:
    """What pipeline/classify.py found for this cloud, which it leaves beside it."""
    saved, found = classes.file_of(path), None
    if saved.exists():
        try:
            with np.load(saved) as held:
                if str(held["stamp"]) == classes.stamp(path) and len(held["classes"]) == total:
                    found = held["classes"]
        except (OSError, KeyError, ValueError):
            pass
    marked = classes.noise(path, total)
    if marked is not None:  # stray points show as noise, classified or not
        if found is None:
            import laspy

            with laspy.open(path) as reader:
                found = np.concatenate([np.asarray(c.classification, np.uint8)
                                        for c in reader.chunk_iterator(4_000_000)])
        found[marked] = classes.NOISE
    return found


def offset_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.stem + "_offset.xyz")


def load(path: str | Path, progress=lambda fraction, message: None) -> Model:
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        return _load_raster(Path(path), progress)
    if Path(path).suffix.lower() not in (".las", ".laz"):
        return _load_surface(Path(path))
    kept = view_file(Path(path))
    if kept is None:
        return _load_las(Path(path), progress)
    stamp = _view_stamp(Path(path))  # before reading, in case the cloud changes meanwhile
    model = _open_view(kept, stamp, progress)
    if model is not None:
        _current_classes(Path(path), model)
    else:
        model = _load_las(Path(path), progress)
        # Written while the user looks, so this opening is no slower for it.
        threading.Thread(target=_keep_view, args=(kept, stamp, model)).start()
    return model


# The prepared cloud, kept beside the dense cloud so that it opens at once the next time.

VIEW_VERSION = 2  # raise when what _load_las prepares changes


def view_file(path: Path) -> Path | None:
    """Only for the cloud this program makes: nothing is written beside other people's files."""
    return path.with_name("dense_view.bin") if path.name.lower() == "dense.las" else None


def _view_stamp(path: Path) -> list:
    return [VIEW_VERSION, classes.stamp(path)]  # classes are read afresh at each opening


def _keep_view(kept: Path, stamp: list, model: Model) -> None:
    data, tiles = model.data, model.tiles
    arrays = {"xyz": np.asarray(data.points)}
    if model.rgb:
        arrays["rgb"] = np.asarray(data.point_data["RGB"])
        arrays["smooth"] = np.asarray(data.point_data[SMOOTH])
    if model.cls is not None:
        arrays["cls"] = model.cls
    if model.intensity is not None:
        arrays["intensity"] = model.intensity
    if model.order is None:
        return  # thinned: too big to be worth keeping
    arrays["order"] = model.order
    head = {"stamp": stamp, "origin": model.origin.tolist(), "total": model.total_points,
            "start": tiles.start.tolist(), "low": tiles.low.tolist(), "high": tiles.high.tolist(),
            "arrays": [[name, a.dtype.str, a.shape] for name, a in arrays.items()]}
    part = kept.with_suffix(".tmp")
    try:
        with open(part, "wb") as out:
            out.write(json.dumps(head).encode() + b"\n")
            for a in arrays.values():
                a.tofile(out)
        part.replace(kept)
    except OSError:  # a full or read-only disk only means opening slowly again
        part.unlink(missing_ok=True)


def _open_view(kept: Path, stamp: list, progress) -> Model | None:
    """The cloud as it was last prepared, or None if there is none for it as it is now."""
    try:
        with open(kept, "rb") as saved:
            head = json.loads(saved.readline())
            if head["stamp"] != stamp:
                return None
            arrays = {}
            for i, (name, kind, shape) in enumerate(head["arrays"]):
                progress(i / len(head["arrays"]), "Reading points")
                a = np.empty(shape, np.dtype(kind))
                if saved.readinto(memoryview(a).cast("B")) != a.nbytes:
                    return None
                arrays[name] = a
    except (OSError, ValueError, KeyError, TypeError):
        return None
    import pyvista as pv

    cloud = pv.PolyData()
    cloud.points = arrays["xyz"]
    if "rgb" in arrays:
        cloud.point_data["RGB"] = arrays["rgb"]
        cloud.point_data[SMOOTH] = arrays["smooth"]
    tiles = pointlod.Tiles(np.array(head["start"], np.int64), np.array(head["low"]),
                           np.array(head["high"]))
    return Model(cloud, np.array(head["origin"]), head["total"], False,
                 "RGB" if "rgb" in arrays else None, tiles, arrays.get("cls"),
                 arrays.get("intensity"), arrays.get("order"))


def map_view(kept: Path, stamp: list):
    """(points, tiles, origin, order) of a prepared cloud, read from disk only as asked for; or None."""
    try:
        with open(kept, "rb") as saved:
            head = json.loads(saved.readline())
            start = saved.tell()
        if head["stamp"] != stamp or head["arrays"][0][0] != "xyz":
            return None
        maps = {}
        for name, kind, shape in head["arrays"]:
            maps[name] = np.memmap(kept, np.dtype(kind), "r", start, tuple(shape))
            start += maps[name].nbytes
        xyz = maps["xyz"]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    tiles = pointlod.Tiles(np.array(head["start"], np.int64), np.array(head["low"]),
                           np.array(head["high"]))
    return xyz, tiles, np.array(head["origin"]), maps.get("order")


def _current_classes(path: Path, model: Model) -> None:
    """The classes as they are now: they change without the cloud changing."""
    if model.order is None:
        return
    saved = _saved_classes(path, model.total_points)
    if saved is None:  # not classified, and no strays marked any more
        model.cls = None
        return
    cls = pointlod.take(saved, model.order, model.tiles)
    unsorted = np.isin(cls, (classes.NEVER, classes.UNCLASSIFIED)).all()
    model.cls = None if unsorted else cls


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
        cls = np.empty(keep, np.uint8)
        strength = np.zeros(keep, np.uint16)
        saved = _saved_classes(path, total)
        for chunk in reader.chunk_iterator(2_000_000):
            pick = slice(None)
            if keep < total:  # exactly `keep` points, spread evenly through the file
                order = np.arange(seen, seen + len(chunk), dtype=np.int64)
                pick = (order + 1) * keep // total > order * keep // total
            found = (np.asarray(chunk.classification, np.uint8) if saved is None
                     else saved[seen:seen + len(chunk)])
            seen += len(chunk)
            x = np.asarray(chunk.x)[pick]
            end = at + len(x)
            cls[at:end] = found[pick]
            strength[at:end] = np.asarray(chunk.intensity)[pick]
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
    if np.isin(cls, (classes.NEVER, classes.UNCLASSIFIED)).all():
        cls = None
    intensity = None
    if strength.any():  # stretched to the range the file really uses
        top = max(float(np.percentile(strength[:: max(1, keep // 200_000)], 99)), 1.0)
        intensity = np.minimum(strength * np.float32(255 / top), 255).astype(np.uint8)
    del strength
    progress(0.75, "Preparing level of detail")
    order, tiles = pointlod.build(xyz)
    xyz = pointlod.take(xyz, order, tiles)
    cls = None if cls is None else pointlod.take(cls, order, tiles)
    intensity = None if intensity is None else pointlod.take(intensity, order, tiles)
    cloud = pv.PolyData()
    cloud.points = xyz  # points only: cells would cost 16 bytes a point for nothing
    if has_rgb:
        rgb = pointlod.take(rgb, order, tiles)
        pointlod.fill_blank(xyz, rgb, tiles,
                            lambda done: progress(0.8 + 0.05 * done, "Filling missing colours"))
        cloud.point_data["RGB"] = rgb
        cloud.point_data[SMOOTH] = pointlod.smooth_colors(
            xyz, rgb, tiles, lambda done: progress(0.85 + 0.15 * done, "Smoothing colours"))
    return Model(cloud, origin, total, False, "RGB" if has_rgb else None, tiles, cls, intensity,
                 order if keep == total else None)


RASTER_SIDE = 2000  # most cells along a DSM or DTM's longer side in the 3D view


def _load_raster(path: Path, progress) -> Model:
    """A DSM or DTM as a surface, shaded as on the Orthomosaic page."""
    import pyvista as pv

    from .raster import Raster

    raster = Raster(path)
    got = raster.read_values(RASTER_SIDE)
    if got is None or not np.isfinite(got[0]).any():
        raise ValueError(f"{path.name} has no heights")
    z, (west, south, east, north) = got
    progress(0.4, "Shading")
    colour = raster._shade(z, (west, south, east, north))[..., :3]
    rows, columns = z.shape
    have = np.isfinite(z)
    origin = np.floor(np.array([west, south, float(np.nanmin(z))]))
    number = np.full(z.shape, -1, np.int64)
    number[have] = np.arange(have.sum())
    r, c = np.nonzero(have)
    points = np.column_stack([
        west + (c + 0.5) * (east - west) / columns - origin[0],
        north - (r + 0.5) * (north - south) / rows - origin[1],
        z[have] - origin[2]]).astype(np.float32)
    progress(0.7, "Building the surface")
    # a square wherever all four corners have a height, wound to face up
    corners = np.stack([number[:-1, :-1], number[1:, :-1], number[1:, 1:], number[:-1, 1:]], axis=-1)
    quads = corners[(corners >= 0).all(axis=-1)]
    faces = np.column_stack([np.full(len(quads), 4), quads]).ravel()
    data = pv.PolyData(points, faces=faces) if len(quads) else pv.PolyData(points)
    data.point_data["RGB"] = colour[have]
    return Model(data, origin, len(points), True, "RGB")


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
