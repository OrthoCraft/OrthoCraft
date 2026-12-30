"""State Plane / UTM lookup and conversion of photo GPS positions."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from pyproj.database import query_crs_info
from pyproj.enums import PJType

from .project import UNITS, CoordinateSystem, Photo

ORTHOMETRIC = "Orthometric"  # above the geoid, with no datum claimed
VERTICAL_DATUMS = (
    ORTHOMETRIC,
    "NAVD88",
    "Ellipsoid height",
    "EGM2008",
    "Local / arbitrary",
)

GEOID = "GEOID12B"  # the one a project gets unless it says otherwise
GEOID_FILE = Path(__file__).resolve().parents[3] / "tools" / "geoid" / "us_noaa_g2012bh0.tif"
GEOID_IMPORTS = GEOID_FILE.parent / "imported"
# Kept with the app: (what it covers, its grids from cdn.proj.org).
GEOIDS = {
    "GEOID12B": ("Hawaii, Alaska, Guam", ("us_noaa_g2012bh0.tif", "us_noaa_g2012ba0.tif",
                                          "us_noaa_g2012bg0.tif")),
    "GEOID18": ("US mainland, Puerto Rico", ("us_noaa_g2018u0.tif", "us_noaa_g2018p0.tif")),
    "EGM2008": ("worldwide", ("us_nga_egm08_25.tif",)),
}
GEOID_TYPES = (".tif", ".tiff", ".gtx", ".bin", ".byn", ".isg")


@dataclass(frozen=True)
class CrsEntry:
    epsg: int
    name: str
    group: str  # "State Plane" or "UTM"
    unit: str
    bounds: tuple[float, float, float, float]  # west, south, east, north

    def covers(self, lon: float, lat: float) -> bool:
        w, s, e, n = self.bounds
        in_lon = w <= lon <= e if w <= e else (lon >= w or lon <= e)
        return in_lon and s <= lat <= n


def unit_of(crs: CRS) -> str:
    factor = crs.axis_info[0].unit_conversion_factor
    for key, metres in UNITS.items():
        if abs(factor - metres) < 1e-9:
            return key
    raise ValueError(f"Unsupported unit in {crs.name}: {crs.axis_info[0].unit_name}")


@lru_cache(maxsize=1)
def catalogue() -> tuple[CrsEntry, ...]:
    """Every non-deprecated US State Plane system and every NAD83/WGS 84 UTM zone."""
    out = []
    for info in query_crs_info(auth_name="EPSG", pj_types=[PJType.PROJECTED_CRS]):
        area = info.area_of_use
        if area is None or "CSRS" in info.name:
            continue
        is_utm = "UTM zone" in info.name and info.name.startswith(("WGS 84 /", "NAD83", "NAD27"))
        is_candidate = info.name.startswith(("NAD27", "NAD83", "NATRF2022", "PATRF2022", "CATRF2022", "MATRF2022"))
        if not (is_utm or is_candidate):
            continue
        crs = CRS.from_epsg(int(info.code))
        if is_utm:
            group = "UTM"
        elif crs.coordinate_operation.name.startswith("SPCS"):
            group = "State Plane"
        else:
            continue
        try:
            unit = unit_of(crs)
        except ValueError:
            continue
        out.append(
            CrsEntry(int(info.code), info.name, group, unit,
                     (area.west, area.south, area.east, area.north))
        )
    return tuple(sorted(out, key=lambda c: c.name))


def find(epsg: int) -> CrsEntry | None:
    return next((c for c in catalogue() if c.epsg == epsg), None)


def definition(cs: CoordinateSystem) -> int | str | None:
    """What names a project's system: its EPSG code, or its WKT if it has none."""
    return cs.epsg or cs.wkt or None


@lru_cache(maxsize=64)
def native_unit(code: int | str) -> str:
    return unit_of(CRS.from_user_input(code))


def _horizontal(found: CRS) -> CRS:
    """A system without its vertical part or datum-shift wrapping."""
    if found.is_compound:
        found = found.sub_crs_list[0]
    return found.source_crs if found.is_bound else found


def usable(found: CRS) -> tuple[int | str, str, str]:
    """(EPSG code or WKT, name, unit) of a system a project can work in."""
    found = _horizontal(found)
    if not found.is_projected:
        raise ValueError(f"{found.name} isn't a projected system, with eastings and northings.")
    unit = unit_of(found)
    code = found.to_epsg(min_confidence=100)
    if code and unit_of(CRS.from_epsg(code)) == unit:
        return code, CRS.from_epsg(code).name, unit
    return found.to_wkt(), found.name, unit


def from_code(code: int) -> tuple[int | str, str, str]:
    try:
        found = CRS.from_epsg(code)
    except Exception as exc:  # pyproj has its own error for an unknown code
        raise ValueError(f"EPSG:{code} isn't a known system.") from exc
    return usable(found)


def from_prj(path) -> tuple[int | str, str, str]:
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace").strip()
    try:
        found = CRS.from_user_input(text)
    except Exception as exc:
        raise ValueError(f"{Path(path).name} doesn't describe a coordinate system.") from exc
    found = _horizontal(found)
    if found.name.lower() in ("", "unknown", "unnamed"):  # call it after its file
        described = found.to_json_dict()
        described["name"] = Path(path).stem
        found = CRS.from_json_dict(described)
    return usable(found)


def projected(epsg: int | str, vertical: str = ORTHOMETRIC, unit: str | None = None) -> CoordinateSystem:
    """A project may use another unit than the zone's own, e.g. Hawaii zone 1
    is only registered in metres but is surveyed in US survey feet."""
    number = epsg if isinstance(epsg, int) else None
    return CoordinateSystem("projected", number, CRS.from_user_input(epsg).name,
                            unit or native_unit(epsg), vertical, wkt="" if number else epsg)


def _scale(cs: CoordinateSystem) -> float:
    """Project units per unit of the registered zone."""
    return UNITS[native_unit(definition(cs))] / UNITS[cs.unit]


def utm_epsg(lon: float, lat: float) -> int:
    """The WGS 84 UTM zone for a position."""
    zone = int((lon + 180) // 6) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


@lru_cache(maxsize=16)
def _from_wgs84(code: int | str) -> Transformer:
    return Transformer.from_crs(4326, CRS.from_user_input(code), always_xy=True)


def to_lonlat(cs: CoordinateSystem, e: float, n: float) -> tuple[float, float]:
    k = _scale(cs)
    return _from_wgs84(definition(cs)).transform(e / k, n / k, direction="INVERSE")


def from_lonlat(cs: CoordinateSystem, lon, lat):
    """Project coordinates for WGS 84 positions; takes numbers or sequences."""
    e, n = _from_wgs84(definition(cs)).transform(lon, lat)
    k = _scale(cs)
    if isinstance(e, (int, float)):
        return e * k, n * k
    return [v * k for v in e], [v * k for v in n]


def imported_geoids() -> list[Path]:
    """The geoid files the user has added, kept with the app."""
    return sorted(p for p in GEOID_IMPORTS.glob("*") if p.suffix.lower() in GEOID_TYPES)


def geoid_label(geoid: str) -> str:
    return geoid if geoid in ("", *GEOIDS) else Path(geoid).stem


def import_geoid(path) -> str:
    """Copy a geoid grid into the app, once it is seen to be one. Returns what to store."""
    path = Path(path)
    if path.suffix.lower() not in GEOID_TYPES:
        raise ValueError(f"Geoid files are read as {', '.join(GEOID_TYPES)}. "
                         f"{path.suffix or 'That file'} isn't one of them.")
    _read_grid(str(path))
    GEOID_IMPORTS.mkdir(parents=True, exist_ok=True)
    kept = GEOID_IMPORTS / path.name
    if kept.resolve() != path.resolve():
        shutil.copy2(path, kept)
    _grid.cache_clear()
    return str(kept)


def _read_grid(path: str):
    """(GDAL dataset, geotransform) of a grid of geoid heights in latitude and longitude."""
    from osgeo import gdal

    name = Path(path).name
    try:
        data = gdal.Open(path)
        band = data.GetRasterBand(1)
        transform = data.GetGeoTransform()
        _, wide, turn, north, skew, tall = transform
        # A first look: a few hundred values spread over it are enough to tell a geoid.
        look = band.ReadAsArray(buf_xsize=min(data.RasterXSize, 64),
                                buf_ysize=min(data.RasterYSize, 64)).astype(float)
    except (RuntimeError, AttributeError) as exc:
        raise ValueError(f"{name} can't be read as a geoid grid.") from exc
    if turn or skew or not (0 < wide < 5 and -5 < tall < 0 and -91 <= north <= 91):
        raise ValueError(f"{name} isn't a grid in latitude and longitude.")
    if not (np.abs(look[look != band.GetNoDataValue()]) <= 200).any():
        raise ValueError(f"{name} holds no geoid heights.")  # none is that far from the ellipsoid
    return data, transform


@lru_cache(maxsize=8)
def _grid(path: str):
    return _read_grid(path)


def _height_from(path: Path, lon: float, lat: float) -> float | None:
    """A grid's height between its four nearest cells; None where it has nothing."""
    data, (west, wide, _, north, _, tall) = _grid(str(path))
    columns, rows = data.RasterXSize, data.RasterYSize
    # Columns are counted eastward from the west edge, whichever way longitudes are written.
    x, y = ((lon - west - wide / 2) % 360) / wide, (lat - north) / tall - 0.5
    row, column = int(y // 1), int(x // 1)
    around = columns * wide >= 359.99  # a worldwide grid has no east edge
    if not (0 <= row < rows - 1 and 0 <= column < (columns if around else columns - 1)):
        return None
    band = data.GetRasterBand(1)
    right = (column + 1) % columns
    a, c = band.ReadAsArray(column, row, 1, 2).astype(float).ravel()
    b, d = band.ReadAsArray(right, row, 1, 2).astype(float).ravel()
    none = band.GetNoDataValue()
    if any(v == none or not abs(v) <= 200 for v in (a, b, c, d)):
        return None
    fx, fy = x - column, y - row
    return float((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)


def geoid_height(lon: float, lat: float, geoid: str = GEOID) -> float:
    """Metres the geoid lies above the ellipsoid."""
    built_in = GEOIDS.get(geoid)
    paths = [GEOID_FILE.parent / name for name in built_in[1]] if built_in else [Path(geoid)]
    for path in paths:  # a geoid published by region: the first that covers the place
        if not path.is_file():
            raise ValueError(f"The geoid file is missing: {path}")
        height = _height_from(path, lon, lat)
        if height is not None:
            return height
    raise ValueError(f"{geoid_label(geoid)} doesn't cover these photos. "
                     "Choose another geoid or none in Coordinate System.")


def photo_position(photo: Photo, cs: CoordinateSystem) -> tuple[float, float, float] | None:
    """Photo GPS in project coordinates, or None when that isn't possible.

    A local system has no known relation to GPS until control points tie them
    together, so local projects have no photo positions before processing.
    Altitude has its unit converted, and the geoid taken off if the project asks for it.
    """
    if cs.is_local or not photo.geolocated:
        return None
    e, n = _from_wgs84(definition(cs)).transform(photo.lon, photo.lat)
    k = _scale(cs)
    height = photo.alt or 0.0
    if cs.geoid and photo.alt is not None:
        height -= geoid_height(photo.lon, photo.lat, cs.geoid)
    return e * k, n * k, height / UNITS[cs.unit]


def point_area_problem(cs: CoordinateSystem, e: float, n: float) -> str | None:
    """Catch swapped N/E, wrong zone and wrong unit by checking the zone's extent."""
    if cs.is_local:
        return None
    entry = find(cs.epsg)
    if entry is None:
        return None

    def inside(x, y):
        lon, lat = to_lonlat(cs, x, y)
        return abs(lon) <= 180 and abs(lat) <= 90 and entry.covers(lon, lat)

    if inside(e, n):
        return None
    if inside(n, e):
        return "outside the zone; easting and northing look swapped"
    return "outside the selected zone"
