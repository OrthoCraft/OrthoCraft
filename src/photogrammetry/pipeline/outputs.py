"""The extra files the Orthomosaic step can make: a copy of the mosaic without
transparency, map tiles, surface points, a ground model and contour lines.

Everything here is in the project's coordinates and unit. Surface heights come in
through `sample(east, north)`, which returns (heights, trusted) for every
(north, east) pair of the two coordinate rows.
"""

from __future__ import annotations

import shutil
import tempfile
import time
import zlib
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from osgeo import gdal, ogr, osr
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator

from ..core import georef
from ..core.dxf import INSUNITS

gdal.UseExceptions()

EMPTY = -9999.0
MAJOR = 5  # every fifth contour is a major one
_GROUND_CELL = 0.25  # metres: the finest grid the ground filter works on


def grid(sample, low, high, cell: float):
    """Heights over a north-up grid of cell size. Returns (z, west, north); NaN where
    the surface can't be trusted."""
    west, south = low
    columns = max(int(np.ceil((high[0] - west) / cell)), 1)
    rows = max(int(np.ceil((high[1] - south) / cell)), 1)
    north = south + rows * cell
    east = west + (np.arange(columns) + 0.5) * cell
    norths = north - (np.arange(rows) + 0.5) * cell
    z, trusted = sample(east, norths)
    return np.where(trusted, z, np.nan), west, north


def ground(z: np.ndarray, cell: float, unit: float) -> np.ndarray:
    """The surface with buildings, cars and vegetation taken off (approximate).

    A progressive morphological filter: things narrower than a growing window that
    stand above it are removed, then the gaps are filled from the ground around them.
    cell is in the project's unit, unit is metres per project unit."""
    have = ~np.isnan(z)
    if not have.any():
        return z.copy()
    filled = z[tuple(ndimage.distance_transform_edt(~have, return_distances=False,
                                                    return_indices=True))] * unit
    step = cell * unit  # metres
    surface, standing = filled.copy(), np.zeros(z.shape, bool)
    previous = 0.0
    for width in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        size = int(round(width / step)) | 1
        opened = ndimage.grey_opening(surface, size=size)
        # How much real ground may rise between two window sizes.
        allowed = min(0.2 + 0.15 * (width - previous), 2.0)
        found = surface - opened > allowed
        standing |= found
        surface = np.where(found, opened, surface)
        previous = width
    # Take the edges of what was found too.
    standing = ndimage.binary_dilation(standing, iterations=max(int(round(0.3 / step)), 1))
    good = have & ~standing
    if not good.any():
        return np.where(have, surface / unit, np.nan)
    result = np.where(good, filled, np.nan)
    holes = ~good
    rim = good & ndimage.binary_dilation(holes, iterations=2)
    at = np.column_stack(np.nonzero(rim))
    if len(at) >= 3:
        missing = np.column_stack(np.nonzero(holes))
        try:
            result[holes] = LinearNDInterpolator(at, filled[rim])(missing)
        except RuntimeError:  # every rim cell on one line
            pass
    left = np.isnan(result)
    if left.any():
        result = result[tuple(ndimage.distance_transform_edt(left, return_distances=False,
                                                             return_indices=True))]
    return np.where(have, result / unit, np.nan)


def contours(z: np.ndarray, west: float, north: float, cell, base: float,
             interval: float, least: int) -> list[tuple[float, np.ndarray]]:
    """(height, (n, 2) east and north) of every contour line with at least `least` vertices."""
    if interval <= 0 or np.isnan(z).all():
        return []
    rows, columns = z.shape
    wide, tall = (cell, cell) if np.isscalar(cell) else cell
    raster = gdal.GetDriverByName("MEM").Create("", columns, rows, 1, gdal.GDT_Float64)
    raster.SetGeoTransform((west, wide, 0, north, 0, -tall))
    band = raster.GetRasterBand(1)
    band.SetNoDataValue(EMPTY)
    band.WriteArray(np.where(np.isnan(z), EMPTY, z))
    source = ogr.GetDriverByName("MEM").CreateDataSource("")
    layer = source.CreateLayer("contours")
    layer.CreateField(ogr.FieldDefn("elev", ogr.OFTReal))
    gdal.ContourGenerateEx(band, layer, options=[
        f"LEVEL_INTERVAL={interval}", f"LEVEL_BASE={base}", "ELEV_FIELD=0",
        f"NODATA={EMPTY}"])
    lines = []
    for feature in layer:
        points = np.array(feature.GetGeometryRef().GetPoints())[:, :2]
        if len(points) >= max(least, 2):
            lines.append((round(feature.GetField("elev"), 6), points))
    return lines


def _major(height: float, base: float, interval: float, every: int = MAJOR) -> bool:
    return round((height - base) / interval) % every == 0


def save_shp(path: Path, lines, wkt: str) -> None:
    driver = ogr.GetDriverByName("ESRI Shapefile")
    if path.exists():
        driver.DeleteDataSource(str(path))
    srs = osr.SpatialReference()
    srs.ImportFromWkt(georef.flat(wkt))  # a .prj has no usual place for the vertical part
    source = driver.CreateDataSource(str(path))
    layer = source.CreateLayer(path.stem, srs, ogr.wkbLineString25D)
    layer.CreateField(ogr.FieldDefn("ELEV", ogr.OFTReal))
    for height, points in lines:
        line = ogr.Geometry(ogr.wkbLineString25D)
        for e, n in points:
            line.AddPoint(float(e), float(n), float(height))
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetField("ELEV", float(height))
        feature.SetGeometry(line)
        layer.CreateFeature(feature)
    source = None


def save_dxf(path: Path, lines, base: float, interval: float, unit_name: str,
             every: int = MAJOR) -> None:
    """Contours at their true height, on major and minor layers, for CAD."""
    import ezdxf

    drawing = ezdxf.new("R2010")
    drawing.header["$INSUNITS"] = INSUNITS[unit_name]
    drawing.header["$MEASUREMENT"] = 1 if unit_name == "m" else 0
    drawing.layers.add("CONTOUR-MAJOR", color=2)
    drawing.layers.add("CONTOUR-MINOR", color=8)
    space = drawing.modelspace()
    for height, points in lines:
        layer = "CONTOUR-MAJOR" if _major(height, base, interval, every) else "CONTOUR-MINOR"
        space.add_lwpolyline(points.tolist(), dxfattribs={"layer": layer, "elevation": height})
    drawing.saveas(path)


LANDXML_UNITS = {
    "m": '<Metric areaUnit="squareMeter" linearUnit="meter" volumeUnit="cubicMeter" '
         'temperatureUnit="celsius" pressureUnit="milliBars"/>',
    "ft": '<Imperial areaUnit="squareFoot" linearUnit="foot" volumeUnit="cubicYard" '
          'temperatureUnit="fahrenheit" pressureUnit="inHG"/>',
    "us-ft": '<Imperial areaUnit="squareFoot" linearUnit="USSurveyFoot" volumeUnit="cubicYard" '
             'temperatureUnit="fahrenheit" pressureUnit="inHG"/>',
}


def save_landxml(path: Path, points, faces, unit_name: str, name: str, lines=()) -> None:
    """A TIN surface that Civil 3D imports as a surface. LandXML lists northing first."""
    name = escape(name, {'"': "&quot;"})
    with open(path, "w", encoding="utf-8") as out:
        out.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                  '<LandXML xmlns="http://www.landxml.org/schema/LandXML-1.2" version="1.2" '
                  f'date="{time.strftime("%Y-%m-%d")}" time="{time.strftime("%H:%M:%S")}">\n'
                  f"<Units>{LANDXML_UNITS[unit_name]}</Units>\n"
                  f'<Surfaces>\n<Surface name="{name}">\n')
        if lines:
            out.write("<SourceData>\n<Breaklines>\n")
            for i, (layer, run) in enumerate(lines, 1):
                listed = " ".join(f"{n:.4f} {e:.4f} {z:.4f}" for e, n, z in run.tolist())
                out.write(f'<Breakline brkType="standard" name="{escape(layer, {chr(34): "&quot;"})} '
                          f'{i}">\n<PntList3D>{listed}</PntList3D>\n</Breakline>\n')
            out.write("</Breaklines>\n</SourceData>\n")
        out.write('<Definition surfType="TIN">\n<Pnts>\n')
        for i, (e, n, z) in enumerate(points.tolist(), 1):
            out.write(f'<P id="{i}">{n:.4f} {e:.4f} {z:.4f}</P>\n')
        out.write("</Pnts>\n<Faces>\n")
        for a, b, c in (faces + 1).tolist():
            out.write(f"<F>{a} {b} {c}</F>\n")
        out.write("</Faces>\n</Definition>\n</Surface>\n</Surfaces>\n</LandXML>\n")


def save_pdf(path: Path, lines, base: float, interval: float, unit_name: str) -> None:
    """A one page drawing of the contours, fitted to a 36 by 24 inch sheet."""
    wide, high, edge = 36 * 72, 24 * 72, 36
    draw = ["1 J 1 j"]
    if lines:
        every = np.concatenate([p for _, p in lines])
        low, top = every.min(0), every.max(0)
        span = np.maximum(top - low, 1e-6)
        scale = float(min((wide - 2 * edge) / span[0], (high - 3 * edge) / span[1]))
        for height, points in lines:
            major = _major(height, base, interval)
            at = (points - low) * scale + edge
            draw.append("0.45 0.25 0.1 RG 1.2 w" if major else "0.6 0.6 0.6 RG 0.5 w")
            draw.append(f"{at[0, 0]:.1f} {at[0, 1]:.1f} m "
                        + " ".join(f"{x:.1f} {y:.1f} l" for x, y in at[1:]) + " S")
            if major and len(points) > 30:
                x, y = at[len(at) // 2]
                draw.append(f"BT /F1 8 Tf {x:.1f} {y:.1f} Td ({height:g}) Tj ET")
    draw.append(f"BT /F1 14 Tf {edge} {high - edge} Td (Contour interval {interval:g} "
                f"{unit_name}. From an approximate ground model.) Tj ET")
    content = zlib.compress("\n".join(draw).encode("latin-1"))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wide} {high}] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>".encode(),
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(content) + content
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, starts = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        starts.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % s for s in starts)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, table)
    path.write_bytes(bytes(out))


def save_points(folder: Path, z: np.ndarray, west: float, north: float, cell: float,
                xyz: bool, las: bool, laz: bool, wkt: str = "") -> None:
    """The surface as points on a regular grid."""
    rows, columns = np.nonzero(~np.isnan(z))
    points = np.column_stack([west + (columns + 0.5) * cell, north - (rows + 0.5) * cell,
                              z[rows, columns]])
    if xyz:
        np.savetxt(folder / "grid_dsm.xyz", points, "%.3f")
    if not (las or laz):
        return
    import laspy

    header = laspy.LasHeader(point_format=0, version="1.2")
    header.scales = [0.001] * 3
    header.offsets = np.floor(points.min(0)) if len(points) else [0.0] * 3
    georef.stamp(header, wkt)
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = points[:, 0], points[:, 1], points[:, 2]
    for wanted, name in ((las, "grid_dsm.las"), (laz, "grid_dsm.laz")):
        if wanted:
            cloud.write(folder / name)


def export_points(source: str, path: Path, spacing: float) -> None:
    """A DSM or DTM as points on a regular grid, to .xyz, .las or .laz."""
    ds = gdal.Open(source)
    west, cell_x, _, north, _, cell_y = ds.GetGeoTransform()
    columns = max(int(round(ds.RasterXSize * cell_x / spacing)), 1)
    rows = max(int(round(ds.RasterYSize * -cell_y / spacing)), 1)
    nodata = ds.GetRasterBand(1).GetNoDataValue()
    z = ds.GetRasterBand(1).ReadAsArray(0, 0, ds.RasterXSize, ds.RasterYSize,
                                        columns, rows).astype(float)
    if nodata is not None:
        z[z == nodata] = np.nan
    wkt = ds.GetProjection()
    spacing = ds.RasterXSize * cell_x / columns
    ds = None
    with tempfile.TemporaryDirectory(dir=path.parent) as made:
        kind = path.suffix.lower()[1:]
        save_points(Path(made), z, west, north, spacing, kind == "xyz", kind == "las",
                    kind == "laz", wkt)
        (Path(made) / f"grid_dsm.{kind}").replace(path)


def save_raster(path: Path, z: np.ndarray, west: float, north: float, cell: float,
                wkt: str) -> None:
    rows, columns = z.shape
    ds = gdal.GetDriverByName("GTiff").Create(str(path), columns, rows, 1, gdal.GDT_Float32,
                                              ["TILED=YES", "COMPRESS=DEFLATE", "TFW=YES"])
    ds.SetGeoTransform((west, cell, 0, north, 0, -cell))
    ds.SetProjection(wkt)
    ds.GetRasterBand(1).SetNoDataValue(EMPTY)
    ds.GetRasterBand(1).WriteArray(np.where(np.isnan(z), EMPTY, z).astype(np.float32))
    ds = None


def resample(path: Path, cell: float) -> None:
    """Make the orthomosaic coarser, to the given pixel size, in place."""
    made = path.with_name(path.stem + ".resampled.tif")
    gdal.Warp(str(made), str(path), xRes=cell, yRes=cell, resampleAlg="average",
              creationOptions=["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2", "BIGTIFF=IF_SAFER",
                               "TFW=YES"],
              multithread=True)
    ds = gdal.Open(str(made), gdal.GA_Update)
    levels = [2 ** i for i in range(1, 9) if max(ds.RasterXSize, ds.RasterYSize) / 2 ** i >= 256]
    ds.BuildOverviews("AVERAGE", levels)
    ds = None
    made.replace(path)
    made.with_suffix(".tfw").replace(path.with_suffix(".tfw"))


def save_opaque(source: Path, path: Path, progress) -> None:
    """A copy of the orthomosaic with no alpha band: white where there is no picture."""
    ds = gdal.Open(str(source))
    width, height = ds.RasterXSize, ds.RasterYSize
    out = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, 3, gdal.GDT_Byte,
        ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2", "BIGTIFF=IF_SAFER", "PHOTOMETRIC=RGB",
         "TFW=YES"])
    out.SetGeoTransform(ds.GetGeoTransform())
    out.SetProjection(ds.GetProjection())
    for top in range(0, height, 1024):
        tall = min(1024, height - top)
        empty = ds.GetRasterBand(4).ReadAsArray(0, top, width, tall) == 0
        for band in (1, 2, 3):
            colour = ds.GetRasterBand(band).ReadAsArray(0, top, width, tall)
            colour[empty] = 255
            out.GetRasterBand(band).WriteArray(colour, 0, top)
        progress((top + tall) / height)
    out = ds = None


def save_tiles(source: Path, folder: Path, progress) -> None:
    """Google Maps tiles of the orthomosaic, with KML for Google Earth."""
    from osgeo_utils import gdal2tiles

    if folder.exists():
        shutil.rmtree(folder)
    progress(0.0)
    gdal2tiles.main(["gdal2tiles", "--quiet", "-k", "--processes=1", str(source), str(folder)])
    progress(1.0)


def write(options, folder: Path, sample, low, high, pixel: float, wkt: str, unit: float,
          unit_name: str, progress, classified=None) -> list[str]:
    """Make whatever the settings ask for. Returns the names of what was made.

    low, high: the site's corners and pixel: the ground sample distance, all in the
    project's unit."""
    made: list[str] = []
    ortho = folder / "orthomosaic.tif"
    if options.opaque:
        save_opaque(ortho, folder / "orthomosaic_no_transparency.tif",
                    lambda f: progress(0.2 * f, "Saving the copy without transparency"))
        made.append("orthomosaic_no_transparency.tif")
    if options.tiles:
        save_tiles(ortho, folder / "tiles", lambda f: progress(0.2 + 0.3 * f, "Making map tiles"))
        made.append("tiles")
    if options.grid_xyz or options.grid_las or options.grid_laz:
        progress(0.5, "Saving surface points")
        cell = max(options.grid_spacing, pixel)
        save_points(folder, *grid(sample, low, high, cell), cell,
                    options.grid_xyz, options.grid_las, options.grid_laz, wkt)
        made += [f"grid_dsm.{k}" for k in ("xyz", "las", "laz") if getattr(options, f"grid_{k}")]
    lines_wanted = options.contour_shp or options.contour_dxf or options.contour_pdf
    if not (options.dtm or lines_wanted):
        return made
    progress(0.6, "Finding the ground")
    cell = max(pixel * options.dtm_resolution, _GROUND_CELL / unit)
    z, west, north = grid(sample, low, high, cell)
    bare = classified(west, north, cell, z.shape) if classified else None
    if bare is None:
        bare = ground(z, cell, unit)
    else:
        bare = np.where(np.isnan(z), np.nan, bare)
    if options.dtm:
        save_raster(folder / "dtm.tif", bare, west, north, cell, wkt)
        made.append("dtm.tif")
    if not lines_wanted:
        return made
    progress(0.8, "Drawing contour lines")
    coarse = max(options.contour_resolution, cell)
    factor = cell / coarse
    have = ~np.isnan(bare)
    if factor < 0.99:  # average down to the contour grid
        # Holes and the outside take the nearest ground, and the window is an odd number of
        # cells: an even one would move every line half a cell.
        filled = bare[tuple(ndimage.distance_transform_edt(~have, return_distances=False,
                                                           return_indices=True))]
        filled = ndimage.uniform_filter(filled, max(int(round(1 / factor)), 1) | 1)
        small = ndimage.zoom(filled, factor, order=1, grid_mode=True, mode="nearest")
        keep = ndimage.zoom(have.astype(np.float32), factor, order=1, grid_mode=True,
                            mode="nearest") > 0.5
        # The small grid covers the same ground, so its cells are not quite the size asked.
        coarse = (bare.shape[1] * cell / small.shape[1], bare.shape[0] * cell / small.shape[0])
        bare = np.where(keep, small, np.nan)
    else:
        coarse = cell
    lines = contours(bare, west, north, coarse, options.contour_base, options.contour_interval,
                     options.contour_vertices)
    if options.contour_shp:
        save_shp(folder / "contours.shp", lines, wkt)
        made.append("contours.shp")
    if options.contour_dxf:
        save_dxf(folder / "contours.dxf", lines, options.contour_base, options.contour_interval,
                 unit_name)
        made.append("contours.dxf")
    if options.contour_pdf:
        save_pdf(folder / "contours.pdf", lines, options.contour_base, options.contour_interval,
                 unit_name)
        made.append("contours.pdf")
    return made
