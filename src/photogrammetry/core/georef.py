"""The coordinate system as exported files record it: horizontal and vertical, in the
project's unit. GeoTIFFs hold it through GDAL; LAS and LAZ hold the same GeoTIFF keys."""

from __future__ import annotations

import io
import json
import struct

from osgeo import gdal, osr

from .crs import ORTHOMETRIC, find, native_unit, definition
from .project import UNITS, CoordinateSystem

osr.UseExceptions()

NAMES = {"m": "metre", "ft": "foot", "us-ft": "US survey foot"}
# NOAA defines no vertical datum for Hawaii, NAVD88 included.
HAWAII = "Hawaii Local Orthometric height (OPUS)"
# Registered vertical systems: datum: (unit: EPSG code).
_REGISTERED = {"NAVD88": {"m": 5703, "us-ft": 6360, "ft": 8228}, "EGM2008": {"m": 3855}}
_KEYS = (34735, 34736, 34737)  # the GeoTIFF tags: directory, numbers, text
_KEY_NAMES = ("GeoKeyDirectoryTag", "GeoDoubleParamsTag", "GeoAsciiParamsTag")


def reference(code: int | str) -> osr.SpatialReference:
    """GDAL's form of an EPSG code or a WKT, taking eastings before northings."""
    srs = osr.SpatialReference()
    if isinstance(code, int):
        srs.ImportFromEPSG(code)
    else:
        srs.SetFromUserInput(code)
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


def in_hawaii(cs: CoordinateSystem) -> bool:
    entry = find(cs.epsg) if cs.epsg else None
    if entry is None:
        return False
    west, south, east, north = entry.bounds
    return "Hawaii" in entry.name or (west >= -162 and east <= -154 and 18 <= south and north <= 24)


def vertical_name(cs: CoordinateSystem) -> str:
    """What the heights are, as files and the report say it."""
    if cs.vertical in (ORTHOMETRIC, "NAVD88") and in_hawaii(cs):
        return HAWAII
    return "Orthometric height" if cs.vertical == ORTHOMETRIC else cs.vertical


def _vertical(cs: CoordinateSystem) -> osr.SpatialReference:
    srs, unit = osr.SpatialReference(), cs.unit
    name = vertical_name(cs)
    code = _REGISTERED.get(name, {}).get(unit)
    if code:
        srs.ImportFromEPSG(code)
        return srs
    datum = {"EGM2008": "EGM2008 geoid", "Ellipsoid height": "Ellipsoid"}.get(name, name)
    # GDAL knows a unit in GeoTIFF keys only by its registered size, to the last digit. With
    # any other it writes no unit, and the heights are then read as metres.
    size, code = {"m": ("1", 9001), "ft": ("0.3048", 9002),
                  "us-ft": ("0.304800609601219", 9003)}[unit]
    srs.ImportFromWkt(f'VERT_CS["{name} ({NAMES[unit]})",VERT_DATUM["{datum}",2005],'
                      f'UNIT["{NAMES[unit]}",{size},AUTHORITY["EPSG","{code}"]],'
                      'AXIS["Gravity-related height",UP]]')
    return srs


def wkt(cs: CoordinateSystem, vertical: bool = True) -> str:
    """The project's coordinate system, in the project's unit; "" for a local one."""
    if not definition(cs):
        return ""
    srs = reference(definition(cs))
    if native_unit(definition(cs)) != cs.unit:
        name = NAMES[cs.unit]
        srs.SetLinearUnitsAndUpdateParameters(name, UNITS[cs.unit])
        label = f"{srs.GetName()} ({name})"
        described = json.loads(srs.ExportToPROJJSON())
        described["name"] = label
        described.pop("id", None)  # it is no longer the registered system
        srs.SetFromUserInput(json.dumps(described))
    if not vertical:
        return srs.ExportToWkt()
    both = osr.SpatialReference()
    both.SetCompoundCS(f"{srs.GetName()} + {vertical_name(cs)}", srs, _vertical(cs))
    return both.ExportToWkt()


def flat(text: str) -> str:
    """A coordinate system without its vertical part."""
    if not text:
        return ""
    srs = osr.SpatialReference()
    srs.ImportFromWkt(text)
    if srs.IsCompound():
        srs.StripVertical()
    return srs.ExportToWkt()


def stamp(header, text: str) -> None:
    """Record a coordinate system in a laspy header, replacing any it has."""
    import laspy
    from PIL import Image

    if not text:
        return
    name = "/vsimem/las_keys.tif"  # GDAL knows how to spell any system in GeoTIFF keys
    ds = gdal.GetDriverByName("GTiff").Create(name, 1, 1, 1, gdal.GDT_Byte)
    ds.SetGeoTransform((0, 1, 0, 0, 0, -1))
    ds.SetProjection(text)
    ds = None
    f = gdal.VSIFOpenL(name, "rb")
    try:
        data = bytes(gdal.VSIFReadL(1, gdal.VSIStatL(name).size, f))
    finally:
        gdal.VSIFCloseL(f)
        gdal.Unlink(name)
    with Image.open(io.BytesIO(data)) as image:
        tags = [image.tag_v2.get(k) for k in _KEYS]
    if not tags[0]:
        return
    header.vlrs = type(header.vlrs)(v for v in header.vlrs if v.user_id != "LASF_Projection")
    for code, title, value in zip(_KEYS, _KEY_NAMES, tags):
        if not value:
            continue
        if code == 34737:
            raw = value.encode("latin-1").rstrip(b"\0") + b"\0"
        else:
            raw = struct.pack(f"<{len(value)}{'H' if code == 34735 else 'd'}", *value)
        header.vlrs.append(laspy.VLR("LASF_Projection", code, title, raw))


def of_las(header) -> str:
    """The coordinate system a LAS file records, or ""."""
    held = {}
    for v in header.vlrs:
        if v.user_id == "LASF_Projection" and v.record_id in _KEYS:
            held[v.record_id] = v.record_data_bytes()
    if _KEYS[0] not in held:
        crs = header.parse_crs()
        return crs.to_wkt() if crs else ""
    name = "/vsimem/las_read.tif"
    gdal.FileFromMemBuffer(name, _tiff(held))
    try:
        return gdal.Open(name).GetProjection()
    finally:
        gdal.Unlink(name)


def _tiff(held: dict[int, bytes]) -> bytes:
    """A one pixel GeoTIFF with these keys, for GDAL to read them back from."""
    entries = [(256, 3, struct.pack("<H", 1)), (257, 3, struct.pack("<H", 1)),
               (258, 3, struct.pack("<H", 8)), (259, 3, struct.pack("<H", 1)),
               (262, 3, struct.pack("<H", 1)), (273, 4, None), (277, 3, struct.pack("<H", 1)),
               (278, 3, struct.pack("<H", 1)), (279, 4, struct.pack("<I", 1)),
               (33550, 12, struct.pack("<3d", 1, 1, 0)), (33922, 12, struct.pack("<6d", *[0] * 6))]
    entries += [(k, {34735: 3, 34736: 12, 34737: 2}[k], held[k]) for k in sorted(held)]
    at = 8 + 2 + 12 * len(entries) + 4
    pixel, table, extra = at, b"", b"\0\0"
    for tag, kind, raw in entries:
        raw = struct.pack("<I", pixel) if raw is None else raw
        count = len(raw) // {2: 1, 3: 2, 4: 4, 12: 8}[kind]
        if len(raw) <= 4:
            value = raw.ljust(4, b"\0")
        else:
            value = struct.pack("<I", at + len(extra))
            extra += raw + b"\0" * (len(raw) % 2)
        table += struct.pack("<HHI", tag, kind, count) + value
    return b"II*\0" + struct.pack("<IH", 8, len(entries)) + table + b"\0" * 4 + extra
