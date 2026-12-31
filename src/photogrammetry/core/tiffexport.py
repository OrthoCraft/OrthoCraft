"""Export the orthomosaic or a surface model as GeoTIFF, with the choices Global Mapper offers.

The chosen area and pixel size are first laid out as a virtual warp of the source, so nothing
is read until a file is written. Each file (one, or one per tile) is then cut from that.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr

from . import linework, localshift
from .project import KIND_POINT, KIND_POLYGON, UNITS, Project

gdal.UseExceptions()

PALETTE, RGB, MONO, MULTI = "palette", "rgb", "mono", "multi"
ELEV16, ELEV32, FLOAT32 = "int16", "int32", "float32"
IMAGE_TYPES, HEIGHT_TYPES = (PALETTE, RGB, MONO, MULTI), (ELEV16, ELEV32, FLOAT32)
GAP = 400  # pixels: holes up to this size count as small gaps
STRIP = 1024  # rows handled at a time


@dataclass
class Options:
    kind: str = RGB
    bits: int = 8  # multi-band only
    bands: int = 4
    vertical: str = ""  # unit the heights are written in; "" for the project's
    resampling: str = "default"  # default, near, bilinear, cubic
    spacing: tuple[float, float] | None = None  # None keeps the source's pixels
    dpi: int = 0
    compression: str = "NONE"  # LZW, DEFLATE, JPEG, NONE
    quality: int = 75
    transparent: bool = True
    tiled: bool = True
    nodata: float = -32767
    linework: bool = False
    fill_gaps: bool = False
    tfw: bool = True
    prj: bool = True
    overviews: bool = True
    # One of: ("none",), ("grid", rows, columns), ("pixels", w, h), ("ground", w, h)
    tiling: tuple = ("none",)
    skip_empty: bool = True


def size_of(source: str | Path):
    """(bounds, pixel width, pixel height, is elevation) of a north-up raster."""
    data = gdal.Open(str(source))
    west, dx, _, north, _, dy = data.GetGeoTransform()
    bounds = (west, north + data.RasterYSize * dy, west + data.RasterXSize * dx, north)
    return bounds, dx, -dy, data.RasterCount < 3


def moved_view(source: str | Path, path: str | Path, shift) -> None:
    """A virtual copy of the source placed in local coordinates. It may be turned."""
    data = gdal.Open(str(source))
    west, dx, _, north, _, dy = data.GetGeoTransform()
    e, n = (float(v) for v in shift.apply(west, north))
    m = shift.matrix
    view = gdal.GetDriverByName("VRT").CreateCopy(str(path), data)
    view.SetProjection("")
    view.SetGeoTransform((e, m[0, 0] * dx, m[0, 1] * dy, n, m[1, 0] * dx, m[1, 1] * dy))


def local_bounds(source: str | Path, shift):
    """(west, south, east, north) of the source once moved."""
    west, south, east, north = size_of(source)[0]
    e, n = shift.apply([west, east, east, west], [north, north, south, south])
    return float(e.min()), float(n.min()), float(e.max()), float(n.max())


def outline(bounds) -> list | None:
    """The export bounds as [(e, n), ...]. A plain (w, s, e, n) box is turned into corners."""
    if not bounds:
        return None
    if isinstance(bounds[0], (int, float)):
        w, s, e, n = bounds
        return [(w, n), (e, n), (e, s), (w, s)]
    return [(float(p[0]), float(p[1])) for p in bounds]


def snap(bounds, source):
    """The area cut to the raster and widened to whole source pixels."""
    (west, south, east, north), dx, dy, _ = size_of(source)
    w, s, e, n = bounds
    w, e = max(w, west), min(e, east)
    s, n = max(s, south), min(n, north)
    if e - w <= 0 or n - s <= 0:
        raise ValueError("That area doesn't touch the picture.")
    left, right = math.floor((w - west) / dx + 1e-6), math.ceil((e - west) / dx - 1e-6)
    top, bottom = math.floor((north - n) / dy + 1e-6), math.ceil((north - s) / dy - 1e-6)
    return (west + left * dx, north - bottom * dy, west + right * dx, north - top * dy)


def _windows(width: int, height: int, tiling: tuple, spacing) -> list:
    """(suffix, x, y, w, h) of every file to write."""
    how = tiling[0]
    if how == "none":
        return [("", 0, 0, width, height)]
    if how == "grid":
        rows, columns = max(int(tiling[1]), 1), max(int(tiling[2]), 1)
        xs = [round(width * i / columns) for i in range(columns + 1)]
        ys = [round(height * i / rows) for i in range(rows + 1)]
    else:
        w, h = tiling[1], tiling[2]
        if how == "ground":
            w, h = w / spacing[0], h / spacing[1]
        w, h = int(round(w)), int(round(h))
        if w < 16 or h < 16:
            raise ValueError("The tiles are too small.")
        xs = list(range(0, width, w)) + [width]
        ys = list(range(0, height, h)) + [height]
    if (len(xs) - 1) * (len(ys) - 1) > 2000:
        raise ValueError("That makes more than 2,000 tiles. Use bigger ones.")
    return [(f"_r{r + 1}_c{c + 1}", xs[c], ys[r], xs[c + 1] - xs[c], ys[r + 1] - ys[r])
            for r in range(len(ys) - 1) for c in range(len(xs) - 1)
            if xs[c + 1] > xs[c] and ys[r + 1] > ys[r]]


def _strips(width: int, height: int):
    for y in range(0, height, STRIP):
        yield y, min(STRIP, height - y)


def _creation(o: Options, bands: int) -> list[str]:
    out = [f"COMPRESS={o.compression}", "BIGTIFF=IF_SAFER", "NUM_THREADS=ALL_CPUS"]
    if o.tiled:
        out.append("TILED=YES")
    if o.tfw:
        out.append("TFW=YES")
    if o.compression == "JPEG":
        out.append(f"JPEG_QUALITY={o.quality}")
        if bands == 3:
            out.append("PHOTOMETRIC=YCBCR")
    return out


def _burn(data, project: Project) -> None:
    """Draw the visible linework layers on an RGB picture, about three pixels wide."""
    west, dx, _, north, _, _ = data.GetGeoTransform()
    east, south = west + data.RasterXSize * dx, north - data.RasterYSize * dx
    for layer in project.layers:
        lines = [f for f in project.features if f.layer == layer.name and not f.hidden]
        if not layer.visible or not lines:
            continue
        store = ogr.GetDriverByName("MEM").CreateDataSource("lines")
        shapes = store.CreateLayer("lines", geom_type=ogr.wkbPolygon)
        for f in lines:
            if f.kind == KIND_POINT:
                shape = ogr.Geometry(ogr.wkbPoint)
                shape.AddPoint_2D(float(f.vertices[0][0]), float(f.vertices[0][1]))
                shape = shape.Buffer(4 * dx)
            else:
                points, _ = linework.tessellate(f, linework.TOLERANCE[project.crs.unit])
                shape = ogr.Geometry(ogr.wkbLineString)
                for e, n, *_ in points:
                    shape.AddPoint_2D(float(e), float(n))
                shape = shape.Buffer(1.5 * dx)
            x0, x1, y0, y1 = shape.GetEnvelope()
            if x1 < west or x0 > east or y1 < south or y0 > north:
                continue
            made = ogr.Feature(shapes.GetLayerDefn())
            made.SetGeometry(shape)
            shapes.CreateFeature(made)
        if shapes.GetFeatureCount():
            color = [int(layer.color[i:i + 2], 16) for i in (1, 3, 5)]
            values = color + [255] * (data.RasterCount - 3)
            gdal.RasterizeLayer(data, list(range(1, len(values) + 1)), shapes,
                                burn_values=values)


def _fill_gaps(data, mask_band, bands: list) -> None:
    """Interpolate small holes, leaving the background round the picture alone."""
    memory = gdal.GetDriverByName("GTiff")
    with tempfile.TemporaryDirectory() as temp:
        sieved = memory.Create(os.path.join(temp, "s.tif"), data.RasterXSize, data.RasterYSize,
                               1, gdal.GDT_Byte, ["COMPRESS=LZW", "BIGTIFF=IF_SAFER"])
        gdal.SieveFilter(mask_band, None, sieved.GetRasterBand(1), GAP, 4)
        holes = memory.Create(os.path.join(temp, "h.tif"), data.RasterXSize, data.RasterYSize,
                              1, gdal.GDT_Byte, ["COMPRESS=LZW", "BIGTIFF=IF_SAFER"])
        for y, rows in _strips(data.RasterXSize, data.RasterYSize):
            was = mask_band.ReadAsArray(0, y, data.RasterXSize, rows)
            now = sieved.GetRasterBand(1).ReadAsArray(0, y, data.RasterXSize, rows)
            hole = (was == 0) & (now != 0)
            holes.GetRasterBand(1).WriteArray(np.where(hole, 0, 255).astype(np.uint8), 0, y)
        for band in bands:
            gdal.FillNodata(band, holes.GetRasterBand(1), 40, 0)
        sieved = holes = None


def _write_picture(view, window, path: Path, o: Options, project: Project, table,
                   report) -> bool:
    """One image file from the virtual warp. False if the tile is empty and was dropped."""
    _, x, y, w, h = window
    alpha = view.RasterCount == 4
    keep = o.transparent and o.kind != MULTI or o.kind == MULTI and o.bands == 4
    work = path.with_name(path.stem + ".work.tif")
    try:
        direct = (o.kind == RGB or o.kind == MULTI) and not (o.linework or o.fill_gaps
                                                              or alpha and not keep)
        source, srcwin = view, [x, y, w, h]
        if not direct:  # changes are made on a full copy of the tile first
            source = gdal.Translate(str(work), view, srcWin=srcwin,
                                    creationOptions=["TILED=YES", "BIGTIFF=IF_SAFER",
                                                     "COMPRESS=LZW"])
            srcwin = [0, 0, w, h]
            if o.linework:
                _burn(source, project)
            if o.fill_gaps and alpha:
                _fill_gaps(source, source.GetRasterBand(4),
                           [source.GetRasterBand(i) for i in (1, 2, 3)])
                band = source.GetRasterBand(4)
                _fill_gaps(source, band, [band])
        if o.skip_empty and o.tiling[0] != "none" and alpha:
            seen = any(source.GetRasterBand(4).ReadAsArray(srcwin[0], srcwin[1] + top, w, rows).any()
                       for top, rows in _strips(w, h))
            if not seen:
                return False

        if alpha and not keep:  # a white background instead of transparency
            if not direct:
                clear_band = source.GetRasterBand(4)
                for i in (1, 2, 3):
                    band = source.GetRasterBand(i)
                    for top, rows in _strips(w, h):
                        a = band.ReadAsArray(0, top, w, rows)
                        a[clear_band.ReadAsArray(0, top, w, rows) == 0] = 255
                        band.WriteArray(a, 0, top)
            alpha = False

        if o.kind == PALETTE:
            colors = 255 if alpha else 256
            out = gdal.GetDriverByName("GTiff").Create(str(path), w, h, 1, gdal.GDT_Byte,
                                                       _creation(o, 1))
            out.SetGeoTransform(source.GetGeoTransform())
            out.SetProjection(source.GetProjection())
            band = out.GetRasterBand(1)
            band.SetRasterColorTable(table)
            rgb = [source.GetRasterBand(i) for i in (1, 2, 3)]
            gdal.DitherRGB2PCT(*rgb, band, table, callback=report)
            if alpha:
                band.SetNoDataValue(colors)
                for top, rows in _strips(w, h):
                    a = band.ReadAsArray(0, top, w, rows)
                    a[source.GetRasterBand(4).ReadAsArray(0, top, w, rows) == 0] = colors
                    band.WriteArray(a, 0, top)
        elif o.kind == MONO:
            out = gdal.GetDriverByName("GTiff").Create(
                str(path), w, h, 1, gdal.GDT_Byte, _creation(o, 1) + ["NBITS=1"])
            out.SetGeoTransform(source.GetGeoTransform())
            out.SetProjection(source.GetProjection())
            for top, rows in _strips(w, h):
                r, g, b = (source.GetRasterBand(i).ReadAsArray(0, top, w, rows).astype(np.float32)
                           for i in (1, 2, 3))
                white = (0.299 * r + 0.587 * g + 0.114 * b) >= 128
                if alpha:
                    white |= source.GetRasterBand(4).ReadAsArray(0, top, w, rows) == 0
                out.GetRasterBand(1).WriteArray(white.astype(np.uint8), 0, top)
                report((top + rows) / h)
        else:
            count = source.RasterCount
            bands = list(range(1, count + 1 if keep else min(count, 3) + 1))
            extra = {}
            if o.kind == MULTI:
                bands = bands[:max(min(o.bands, count), 1)]
                if o.bits == 16:
                    extra = {"outputType": gdal.GDT_UInt16, "scaleParams": [[0, 255, 0, 65535]]}
            elif o.compression == "JPEG" and count == 4:
                bands, extra = [1, 2, 3], {"maskBand": 4}  # a lossy alpha would fringe
            out = gdal.Translate(str(path), source, srcWin=srcwin, bandList=bands,
                                 creationOptions=_creation(o, len(bands)), callback=report,
                                 **extra)
        if o.dpi:
            out.SetMetadataItem("TIFFTAG_XRESOLUTION", str(o.dpi))
            out.SetMetadataItem("TIFFTAG_YRESOLUTION", str(o.dpi))
            out.SetMetadataItem("TIFFTAG_RESOLUTIONUNIT", "2")
        if o.overviews:
            out.FlushCache()
            method = "NEAREST" if o.kind in (PALETTE, MONO) else "AVERAGE"
            levels = [n for n in (2, 4, 8, 16, 32) if min(w, h) // n >= 64]
            if levels:
                out.BuildOverviews(method, levels)
        out = source = None
        return True
    finally:
        source = None
        for extra in (work, work.with_suffix(".tfw"), Path(str(work) + ".aux.xml")):
            extra.unlink(missing_ok=True)


def _write_heights(view, window, path: Path, o: Options, factor: float, report) -> bool:
    _, x, y, w, h = window
    gdal_type = {ELEV16: gdal.GDT_Int16, ELEV32: gdal.GDT_Int32, FLOAT32: gdal.GDT_Float32}[o.kind]
    band = view.GetRasterBand(1)
    empty = band.GetNoDataValue()

    def read(top, rows):
        a = band.ReadAsArray(x, y + top, w, rows).astype(np.float64)
        hole = np.isnan(a) | (a == empty) if empty is not None else np.isnan(a)
        return a, hole

    if o.skip_empty and o.tiling[0] != "none":
        if not any(not read(top, rows)[1].all() for top, rows in _strips(w, h)):
            return False
    west, dx, _, north, _, dy = view.GetGeoTransform()
    out = gdal.GetDriverByName("GTiff").Create(str(path), w, h, 1, gdal_type, _creation(o, 1))
    out.SetGeoTransform((west + x * dx, dx, 0, north + y * dy, 0, dy))
    out.SetProjection(view.GetProjection())
    target = out.GetRasterBand(1)
    target.SetNoDataValue(o.nodata)
    for top, rows in _strips(w, h):
        a, hole = read(top, rows)
        a *= factor
        if o.kind != FLOAT32:
            a = np.rint(a)
        a[hole] = o.nodata
        target.WriteArray(a, 0, top)
        report((top + rows) / h)
    if o.fill_gaps:
        out.FlushCache()
        _fill_gaps(out, target.GetMaskBand(), [target])
    if o.overviews:
        out.FlushCache()
        levels = [n for n in (2, 4, 8, 16, 32) if min(w, h) // n >= 64]
        if levels:
            out.BuildOverviews("NEAREST", levels)
    out = None
    return True


def export(project: Project, source: str | Path, path: str | Path, o: Options, area=None,
           polygon=None, progress=lambda f, message: None, shift=None) -> list[Path]:
    """Write path, or tiles named after it. area is (west, south, east, north), None for all;
    polygon is [(e, n), ...] outside which nothing is kept. Neither changes the project.

    With a localshift.Shift the picture is written in local coordinates, and area and polygon
    are given in those."""
    source, path = str(source), Path(path)
    if path.suffix.lower() not in (".tif", ".tiff"):
        path = path.with_name(path.name + ".tif")
    if path.resolve() == Path(source).resolve():
        raise ValueError("That would overwrite the original. Pick another name.")
    full, dx, dy, is_height = size_of(source)
    if (o.kind in HEIGHT_TYPES) != is_height:
        raise ValueError("That file type doesn't suit this layer.")
    if o.compression == "JPEG" and not (o.kind == RGB or o.kind == MULTI and o.bits == 8):
        raise ValueError("JPEG only works with full color pictures.")
    if is_height:
        _check_nodata(o)
    if shift is not None:
        with tempfile.TemporaryDirectory() as temp:
            placed = os.path.join(temp, "moved.vrt")
            moved_view(source, placed, shift)
            job = replace(project, features=[localshift.moved(f, shift) for f in project.features])
            turned = None
            if shift.turn:  # not north-up until warped: take the size from the unturned source
                turned = (local_bounds(source, shift), dx * shift.scale, dy * shift.scale)
            return _write(job, placed, path, o, area, polygon, progress, is_height, turned)
    return _write(project, source, path, o, area, polygon, progress, is_height, None)


def _check_nodata(o) -> None:
    """The no-data value must be one the file type can hold, or holes would be saved as
    one number and labelled another."""
    if o.kind == FLOAT32:  # NaN is a usual mark for holes in these
        if math.isnan(o.nodata) or abs(o.nodata) <= np.finfo(np.float32).max:
            return
        raise ValueError("The no-data value doesn't fit a 32-bit float file.")
    holds = np.iinfo(np.int16 if o.kind == ELEV16 else np.int32)
    if not (holds.min <= o.nodata <= holds.max and o.nodata == int(o.nodata)):
        raise ValueError(f"The no-data value must be a whole number from {holds.min:,} to "
                         f"{holds.max:,} for this file type, such as -32767.")


def _write(project, source, path, o, area, polygon, progress, is_height, turned) -> list[Path]:
    full, dx, dy = turned or size_of(source)[:3]
    if polygon is not None:
        es, ns = [p[0] for p in polygon], [p[1] for p in polygon]
        box = (min(es), min(ns), max(es), max(ns))
        if area is not None:
            box = (max(box[0], area[0]), max(box[1], area[1]),
                   min(box[2], area[2]), min(box[3], area[3]))
        area = box
    if turned:  # no source pixels to line up with
        w, s, e, n = area or full
        west, south, east, north = max(w, full[0]), max(s, full[1]), min(e, full[2]), min(n, full[3])
        if east <= west or north <= south:
            raise ValueError("That area doesn't touch the picture.")
    else:
        west, south, east, north = snap(area or full, source)
    spacing = o.spacing or (dx, dy)
    if min(spacing) <= 0:
        raise ValueError("The sample spacing must be more than zero.")
    width = max(int(round((east - west) / spacing[0])), 1)
    height = max(int(round((north - south) / spacing[1])), 1)
    if max(width, height) > 200_000:
        raise ValueError("That spacing makes a picture over 200,000 pixels wide.")
    same = math.isclose(spacing[0], dx, rel_tol=1e-6) and math.isclose(spacing[1], dy, rel_tol=1e-6)
    method = o.resampling
    same = same and not turned
    if same:
        method = "near"  # the same pixels, so nothing to work out
    elif method == "default":
        method = "average" if spacing[0] > 1.5 * dx else "bilinear"

    with tempfile.TemporaryDirectory() as temp:
        warp = dict(format="VRT", outputBounds=(west, north - height * spacing[1],
                                                west + width * spacing[0], north),
                    width=width, height=height, resampleAlg=method)
        if polygon is not None:
            ring = ogr.Geometry(ogr.wkbLinearRing)
            for e, n in list(polygon) + [polygon[0]]:
                ring.AddPoint_2D(float(e), float(n))
            shape = ogr.Geometry(ogr.wkbPolygon)
            shape.AddGeometry(ring)
            if not shape.IsValid():
                shape = shape.MakeValid()  # a drawn outline may cross itself
            warp["cutlineWKT"] = shape.ExportToWkt()
            warp["cutlineSRS"] = gdal.Open(source).GetProjection() or None
        if not is_height and gdal.Open(source).RasterCount == 3:
            warp["dstAlpha"] = True  # so the outside of the picture is known
        view = gdal.Warp(os.path.join(temp, "view.vrt"), source, **warp)

        table = None
        if o.kind == PALETTE:
            small = gdal.Translate("", view, format="MEM", bandList=[1, 2, 3],
                                   width=min(width, 2000), height=0 if width > 2000 else height)
            table = gdal.ColorTable()
            alpha = view.RasterCount == 4 and o.transparent
            gdal.ComputeMedianCutPCT(*(small.GetRasterBand(i) for i in (1, 2, 3)),
                                     255 if alpha else 256, table)
            if alpha:
                table.SetColorEntry(255, (0, 0, 0, 0))

        factor = 1.0
        if is_height and o.vertical:
            factor = UNITS[project.crs.unit] / UNITS[o.vertical]
        windows = _windows(width, height, o.tiling, spacing)
        written = []
        for i, window in enumerate(windows):
            out = path.with_name(path.stem + window[0] + path.suffix)

            def report(fraction, *_, at=i):
                progress((at + fraction * 0.95) / len(windows),
                         f"Writing {at + 1} of {len(windows)}" if len(windows) > 1
                         else "Writing the GeoTIFF")
                return 1

            done = False
            try:
                report(0.0)
                if is_height:
                    done = _write_heights(view, window, out, o, factor, report)
                else:
                    done = _write_picture(view, window, out, o, project, table, report)
            except BaseException:
                out.unlink(missing_ok=True)  # never leave a half-written file
                out.with_suffix(".tfw").unlink(missing_ok=True)
                raise
            if not done:
                continue
            written.append(out)
            wkt = view.GetSpatialRef() if view.GetProjection() else None
            if o.prj and wkt is not None:
                out.with_suffix(".prj").write_text(wkt.ExportToWkt(["FORMAT=WKT1_ESRI"]),
                                                   encoding="utf-8")
        view = None
    if not written:
        raise ValueError("Every tile was empty, so nothing was written.")
    return written
