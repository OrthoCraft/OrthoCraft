"""State Plane / UTM lookup and conversion of photo GPS positions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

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

GEOID = "GEOID12B"  # the Hawaii grid, from NOAA by way of cdn.proj.org
GEOID_FILE = Path(__file__).resolve().parents[3] / "tools" / "geoid" / "us_noaa_g2012bh0.tif"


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


@lru_cache(maxsize=64)
def native_unit(epsg: int) -> str:
    return unit_of(CRS.from_epsg(epsg))


def projected(epsg: int, vertical: str = ORTHOMETRIC, unit: str | None = None) -> CoordinateSystem:
    """A project may use another unit than the zone's own, e.g. Hawaii zone 1
    is only registered in metres but is surveyed in US survey feet."""
    return CoordinateSystem("projected", epsg, CRS.from_epsg(epsg).name,
                            unit or native_unit(epsg), vertical)


def _scale(cs: CoordinateSystem) -> float:
    """Project units per unit of the registered zone."""
    return UNITS[native_unit(cs.epsg)] / UNITS[cs.unit]


def utm_epsg(lon: float, lat: float) -> int:
    """The WGS 84 UTM zone for a position."""
    zone = int((lon + 180) // 6) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


@lru_cache(maxsize=16)
def _from_wgs84(epsg: int) -> Transformer:
    return Transformer.from_crs(4326, epsg, always_xy=True)


def to_lonlat(cs: CoordinateSystem, e: float, n: float) -> tuple[float, float]:
    k = _scale(cs)
    return _from_wgs84(cs.epsg).transform(e / k, n / k, direction="INVERSE")


def from_lonlat(cs: CoordinateSystem, lon, lat):
    """Project coordinates for WGS 84 positions; takes numbers or sequences."""
    e, n = _from_wgs84(cs.epsg).transform(lon, lat)
    k = _scale(cs)
    if isinstance(e, (int, float)):
        return e * k, n * k
    return [v * k for v in e], [v * k for v in n]


@lru_cache(maxsize=1)
def _geoid_grid():
    from osgeo import gdal

    if not GEOID_FILE.is_file():
        raise ValueError(f"The GEOID12B grid is missing: {GEOID_FILE}")
    data = gdal.Open(str(GEOID_FILE))
    return data.ReadAsArray().astype(float), data.GetGeoTransform()


def geoid_height(lon: float, lat: float) -> float:
    """Metres the geoid lies above the ellipsoid (GEOID12B, Hawaii only)."""
    grid, (west, wide, _, north, _, tall) = _geoid_grid()
    x, y = (lon % 360 - west) / wide - 0.5, (lat - north) / tall - 0.5
    row, column = int(y // 1), int(x // 1)
    if not (0 <= row < grid.shape[0] - 1 and 0 <= column < grid.shape[1] - 1):
        raise ValueError("GEOID12B here covers Hawaii only. Turn it off in Coordinate System.")
    fx, fy = x - column, y - row
    a, b, c, d = grid[row:row + 2, column:column + 2].ravel()
    return float((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)


def photo_position(photo: Photo, cs: CoordinateSystem) -> tuple[float, float, float] | None:
    """Photo GPS in project coordinates, or None when that isn't possible.

    A local system has no known relation to GPS until control points tie them
    together, so local projects have no photo positions before processing.
    Altitude has its unit converted, and the geoid taken off if the project asks for it.
    """
    if cs.is_local or not photo.geolocated:
        return None
    e, n = _from_wgs84(cs.epsg).transform(photo.lon, photo.lat)
    k = _scale(cs)
    height = photo.alt or 0.0
    if cs.geoid and photo.alt is not None:
        height -= geoid_height(photo.lon, photo.lat)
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
