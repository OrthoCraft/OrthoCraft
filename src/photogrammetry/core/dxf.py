"""Linework export for Civil 3D."""

from __future__ import annotations

from pathlib import Path

import ezdxf
from ezdxf import colors

from .project import KIND_POINT, KIND_POLYGON, Project

# $INSUNITS codes: 6 metre, 2 international foot, 21 US survey foot.
_INSUNITS = {"m": 6, "ft": 2, "us-ft": 21}


def export_dxf(project: Project, path: str | Path) -> dict[str, int]:
    """Write visible layers. Returns counts of 3D and 2D-only features.

    Lines with an elevation on every vertex become 3D polylines. If any is
    missing, the line is written flat instead of inventing a height.
    """
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = _INSUNITS[project.crs.unit]
    doc.header["$MEASUREMENT"] = 1 if project.crs.unit == "m" else 0
    msp = doc.modelspace()
    visible = set()
    for layer in project.layers:
        if layer.visible:
            visible.add(layer.name)
            rgb = tuple(int(layer.color[i:i + 2], 16) for i in (1, 3, 5))
            doc.layers.add(layer.name, true_color=colors.rgb2int(rgb))
    counts = {"3d": 0, "2d": 0}
    for f in project.features:
        if f.layer not in visible:
            continue
        attribs = {"layer": f.layer}
        has_z = all(v[2] is not None for v in f.vertices)
        counts["3d" if has_z else "2d"] += 1
        if f.kind == KIND_POINT:
            e, n, z = f.vertices[0]
            msp.add_point((e, n, z if has_z else 0.0), dxfattribs=attribs)
        elif has_z:
            msp.add_polyline3d(f.vertices, close=f.kind == KIND_POLYGON, dxfattribs=attribs)
        else:
            msp.add_lwpolyline([v[:2] for v in f.vertices], close=f.kind == KIND_POLYGON,
                               dxfattribs=attribs)
    doc.saveas(path)
    return counts
