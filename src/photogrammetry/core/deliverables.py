"""Checks on the files handed on to design, read back from the files themselves."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr
from scipy.interpolate import LinearNDInterpolator

from . import georef
from .densereport import sample_raster
from .project import UNITS, Project

CHIP = 1.0  # metres either side of a surveyed point shown on the orthomosaic
_LATER = 60.0  # seconds: files of one run may be written a little apart


@dataclass
class Deliverable:
    name: str
    path: Path
    made: datetime
    detail: str  # pixel size or point count
    system: str  # the coordinate system the file itself records
    note: str  # anything wrong with it, or ""


def _folder(project: Project) -> Path | None:
    for path in (project.products.orthomosaic, project.products.dsm):
        if path and Path(path).parent.is_dir():
            return Path(path).parent
    return None


def filled(project: Project) -> tuple[int, float, bool] | None:
    """(places, area, whether they were coloured in) of ground no photo could see."""
    folder = _folder(project)
    if folder is None:
        return None
    try:
        found = json.loads((folder / "filled_ground.geojson").read_text(encoding="utf-8"))["features"]
    except (OSError, ValueError, KeyError):
        return None
    area = sum(ogr.CreateGeometryFromJson(json.dumps(f["geometry"])).GetArea() for f in found)
    return len(found), area, found[0]["properties"]["shown"] == "filled"


def _system(wkt: str | None, project: Project, vertical: bool = True) -> str:
    """How a file's own coordinate system compares. vertical: whether it should hold one too."""
    if not wkt:
        return "None in the file"
    found = osr.SpatialReference()
    found.ImportFromWkt(wkt)
    wanted = osr.SpatialReference()
    wanted.ImportFromEPSG(project.crs.epsg)
    unit = UNITS[project.crs.unit]
    if abs(wanted.GetLinearUnits() - unit) > 1e-9:  # the project works in another unit
        wanted.SetLinearUnitsAndUpdateParameters(project.crs.unit, unit)
    settings = ("latitude_of_origin", "central_meridian", "scale_factor", "false_easting",
                "false_northing", "standard_parallel_1", "standard_parallel_2")
    same = (found.IsSameGeogCS(wanted) and abs(found.GetLinearUnits() - unit) < 1e-9
            and found.GetAttrValue("PROJECTION") == wanted.GetAttrValue("PROJECTION")
            and all(abs(found.GetProjParm(k) - wanted.GetProjParm(k)) < 1e-6 for k in settings))
    if not same:
        return f"Differs: {found.GetName()}"
    if not vertical:
        return "Matches the project"
    if not found.IsCompound():
        return "Matches; no vertical datum in the file"
    expected = osr.SpatialReference()
    expected.ImportFromWkt(georef.wkt(project.crs))
    name = found.GetAttrValue("VERT_CS")
    return ("Matches the project" if name == expected.GetAttrValue("VERT_CS")
            else f"Matches; heights differ: {name}")


def files(project: Project) -> list[Deliverable]:
    folder, out = _folder(project), []
    if folder is None:
        return out
    dense = Path(project.products.dense) if project.products.dense else None
    surface = folder / "dsm.tif"
    u = project.crs.unit
    for name, file in (("Orthomosaic", "orthomosaic.tif"),
                       ("Orthomosaic without transparency", "orthomosaic_no_transparency.tif"),
                       ("Surface model", "dsm.tif"), ("Ground model", "dtm.tif"),
                       ("Surface points (XYZ)", "grid_dsm.xyz"),
                       ("Surface points (LAS)", "grid_dsm.las"),
                       ("Surface points (LAZ)", "grid_dsm.laz"),
                       ("Contours (SHP)", "contours.shp"), ("Contours (DXF)", "contours.dxf"),
                       ("Contours (PDF)", "contours.pdf"), ("Map tiles", "tiles"),
                       ("Dense point cloud", None)):
        path = dense if file is None else folder / file
        if path is None or not path.exists():
            continue
        detail, system = "", ""
        suffix = path.suffix.lower()
        try:
            if suffix == ".tif":
                data = gdal.Open(str(path))
                detail = f"{data.GetGeoTransform()[1]:.3f} {u} pixels"
                system = _system(data.GetProjection(), project)
            elif suffix in (".las", ".laz"):
                import laspy

                with laspy.open(path) as reader:
                    detail = f"{reader.header.point_count:,} points"
                    system = _system(georef.of_las(reader.header), project)
            elif suffix == ".shp":
                data = ogr.Open(str(path))
                layer = data.GetLayer()
                detail = f"{layer.GetFeatureCount():,} lines"
                srs = layer.GetSpatialRef()
                system = _system(srs.ExportToWkt() if srs else None, project, False)
            elif suffix in (".xyz", ".dxf"):
                system = "This format holds none"
        except (RuntimeError, OSError, ValueError, AttributeError):
            detail = "Could not be read"
        made = path.stat().st_mtime
        note = ""
        if file is not None and dense and dense.exists() and made < dense.stat().st_mtime - _LATER:
            note = "Older than the dense cloud"
        elif (file not in (None, "dsm.tif", "orthomosaic.tif") and surface.exists()
              and made < surface.stat().st_mtime - _LATER):
            note = "Left from an earlier run"
        out.append(Deliverable(name, path, datetime.fromtimestamp(made), detail, system, note))
    return out


def _grid_heights(path: Path, points: list) -> list:
    """(point, height between the grid's points there, or None)."""
    if path.suffix.lower() == ".xyz":
        xyz = np.loadtxt(path, ndmin=2)
    else:
        import laspy

        cloud = laspy.read(path)
        xyz = np.column_stack([cloud.x, cloud.y, cloud.z])
    out = []
    for p in points:
        away = np.hypot(xyz[:, 0] - p.e, xyz[:, 1] - p.n)
        value = None
        if len(away):
            step = np.sort(away)[min(8, len(away) - 1)]
            near = xyz[away <= max(step, 1e-6) * 1.5]
            if len(near) >= 3 and away.min() <= step:
                try:
                    found = float(LinearNDInterpolator(near[:, :2], near[:, 2])(p.e, p.n))
                    value = found if np.isfinite(found) else None
                except RuntimeError:  # all in a line
                    pass
        out.append((p, value))
    return out


def heights(project: Project, points: list) -> dict[str, list]:
    """For each file holding heights: (point, its height there or None)."""
    folder, out = _folder(project), {}
    if folder is None or not points:
        return out
    for name, file in (("Surface model", "dsm.tif"), ("Ground model", "dtm.tif")):
        if (folder / file).exists():
            out[name] = sample_raster(folder / file, points)
    for file in ("grid_dsm.las", "grid_dsm.laz", "grid_dsm.xyz"):
        if (folder / file).exists():  # the three hold the same points
            out["Surface points"] = _grid_heights(folder / file, points)
            break
    return out


def contour_fit(project: Project) -> tuple[float, float] | None:
    """How far contour vertices sit from the ground model: (median, 95th percentile)."""
    folder = _folder(project)
    if folder is None or not (folder / "dtm.tif").exists():
        return None
    lines = []
    if (folder / "contours.shp").exists():
        shapes = ogr.Open(str(folder / "contours.shp"))  # held: the layer dies with it
        for feature in shapes.GetLayer():
            height = feature.GetField("ELEV")
            lines.append((height, np.array(feature.GetGeometryRef().GetPoints())[:, :2]))
    elif (folder / "contours.dxf").exists():
        import ezdxf

        for line in ezdxf.readfile(folder / "contours.dxf").modelspace().query("LWPOLYLINE"):
            lines.append((line.dxf.elevation, np.array(line.get_points("xy"))))
    if not lines:
        return None
    data = gdal.Open(str(folder / "dtm.tif"))
    west, dx, _, north, _, dy = data.GetGeoTransform()
    band = data.GetRasterBand(1)
    z, empty = band.ReadAsArray(), band.GetNoDataValue()
    at = np.concatenate([xy for _, xy in lines])
    level = np.concatenate([np.full(len(xy), h) for h, xy in lines])
    col = ((at[:, 0] - west) / dx).astype(int)
    row = ((at[:, 1] - north) / dy).astype(int)
    ok = (col >= 0) & (col < z.shape[1]) & (row >= 0) & (row < z.shape[0])
    ok[ok] = z[row[ok], col[ok]] != empty
    if not ok.any():
        return None
    off = np.abs(z[row[ok], col[ok]] - level[ok])
    return float(np.median(off)), float(np.percentile(off, 95))


def chips(project: Project, points: list) -> list:
    """(point, picture of the orthomosaic around where its coordinates fall)."""
    path = project.products.orthomosaic
    if not path or not Path(path).exists():
        return []
    data = gdal.Open(str(path))
    west, dx, _, north, _, dy = data.GetGeoTransform()
    half = CHIP / UNITS[project.crs.unit]
    size = int(round(2 * half / dx))
    out = []
    for p in points:
        col, row = int(round((p.e - half - west) / dx)), int(round((p.n + half - north) / dy))
        if col < 0 or row < 0 or col + size > data.RasterXSize or row + size > data.RasterYSize:
            continue
        picture = data.ReadAsArray(col, row, size, size, buf_xsize=160, buf_ysize=160)
        if picture.shape[0] >= 3 and picture[:3].any():
            out.append((p, np.moveaxis(picture[:3], 0, -1)))
    return out
