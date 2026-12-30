"""Linework export for Civil 3D."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import numpy as np
from ezdxf import colors
from osgeo import ogr, osr

from . import crs, georef, linework
from .project import KIND_POINT, KIND_POLYGON, Project

# $INSUNITS codes: 6 metre, 2 international foot, 21 US survey foot.
INSUNITS = {"m": 6, "ft": 2, "us-ft": 21}


def _chosen(project: Project):
    """The features to write, each with whether it keeps its elevations (3D)."""
    layers = {x.name: x for x in project.layers if x.visible and x.export}
    for f in project.features:
        layer = layers.get(f.layer)
        if layer and not f.hidden:
            tol = linework.TOLERANCE[project.crs.unit]
            known = all(v[2] is not None for v in f.vertices) and all(
                not isinstance(k, list) or k[2] is not None for k in linework.pieces(f))
            yield f, layer.elevations and known, tol


def export_dxf(project: Project, path: str | Path) -> dict[str, int]:
    """Write the visible, exported layers. Returns counts of 3D and flat features.

    Lines on a layer with elevations become 3D polylines, with curves and arcs
    as short straight pieces. Layers with elevations off, and lines missing an
    elevation, are written flat at 0 with true arcs.
    """
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = INSUNITS[project.crs.unit]
    doc.header["$MEASUREMENT"] = 1 if project.crs.unit == "m" else 0
    msp = doc.modelspace()
    for layer in project.layers:
        if layer.visible and layer.export:
            rgb = tuple(int(layer.color[i:i + 2], 16) for i in (1, 3, 5))
            doc.layers.add(layer.name, true_color=colors.rgb2int(rgb))
    counts = {"3d": 0, "2d": 0}
    for f, solid, tol in _chosen(project):
        attribs = {"layer": f.layer}
        counts["3d" if solid else "2d"] += 1
        closed = f.kind == KIND_POLYGON
        if f.kind == KIND_POINT:
            e, n, z = f.vertices[0]
            msp.add_point((e, n, z if solid else 0.0), dxfattribs=attribs)
        elif solid:
            pts, _ = linework.tessellate(f, tol)
            if closed:
                pts = pts[:-1]
            msp.add_polyline3d([tuple(map(float, p)) for p in pts], close=closed,
                               dxfattribs=attribs)
        else:
            msp.add_lwpolyline(linework.bulges(f, tol), format="xyb", close=closed,
                               dxfattribs=attribs)
    doc.saveas(path)
    return counts


def export_shapefile(project: Project, path: str | Path) -> dict[str, int]:
    """Lines to <path>, and any spot points to <name>_points.shp beside it."""
    ogr.UseExceptions()
    path = Path(path)
    srs = None
    if crs.definition(project.crs):
        srs = georef.reference(crs.definition(project.crs))
        # The project's unit may not be the zone's own, so describe the unit actually used.
        metres = {"m": 1.0, "ft": 0.3048, "us-ft": 1200 / 3937}[project.crs.unit]
        if srs.IsProjected() and abs(srs.GetLinearUnits() - metres) > 1e-12:
            name = {"m": "metre", "ft": "foot", "us-ft": "US survey foot"}[project.crs.unit]
            srs.SetLinearUnitsAndUpdateParameters(name, metres)
    driver = ogr.GetDriverByName("ESRI Shapefile")
    counts = {"3d": 0, "2d": 0}
    files: dict = {}
    for f, solid, tol in _chosen(project):
        point = f.kind == KIND_POINT
        if point not in files:
            target = path.with_name(path.stem + "_points.shp") if point else path
            if target.exists():
                driver.DeleteDataSource(str(target))
            data = driver.CreateDataSource(str(target))
            layer = data.CreateLayer(target.stem, srs,
                                     ogr.wkbPoint25D if point else ogr.wkbLineString25D)
            layer.CreateField(ogr.FieldDefn("Layer", ogr.OFTString))
            layer.CreateField(ogr.FieldDefn("Heights", ogr.OFTString))
            files[point] = data, layer
        layer = files[point][1]
        counts["3d" if solid else "2d"] += 1
        if point:
            pts = np.array([f.vertices[0]], dtype=object)
            geometry = ogr.Geometry(ogr.wkbPoint25D)
            e, n, z = f.vertices[0]
            geometry.AddPoint(e, n, float(z) if solid else 0.0)
        else:
            pts, _ = linework.tessellate(f, tol)
            geometry = ogr.Geometry(ogr.wkbLineString25D)
            for e, n, z in pts:
                geometry.AddPoint(float(e), float(n), float(z) if solid else 0.0)
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetField("Layer", f.layer)
        if solid:
            feature.SetField("Heights", linework.source_summary(f))
        feature.SetGeometry(geometry)
        layer.CreateFeature(feature)
    files.clear()
    return counts
