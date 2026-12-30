import numpy as np
from osgeo import gdal
from pyproj import CRS

from photogrammetry.core import crs, georef


def test_a_prj_with_no_code_still_places_and_describes(tmp_path):
    made = CRS.from_proj4("+proj=tmerc +lat_0=19 +lon_0=-155.2 +k=1 +x_0=100000 +y_0=50000 "
                          "+datum=NAD83 +units=us-ft +no_defs")
    path = tmp_path / "site grid.prj"
    path.write_text(made.to_wkt("WKT1_ESRI"))
    code, name, unit = crs.from_prj(path)
    assert isinstance(code, str) and name == "site grid" and unit == "us-ft"
    system = crs.projected(code, unit=unit)
    assert system.epsg is None and system.wkt
    np.testing.assert_allclose(crs.to_lonlat(system, *crs.from_lonlat(system, -155.09, 19.7)),
                               (-155.09, 19.7), atol=1e-7)
    assert "site grid" in georef.wkt(system)


def test_an_imported_geoid_grid_is_read_between_its_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(crs, "GEOID_IMPORTS", tmp_path / "imported")
    ds = gdal.GetDriverByName("GTiff").Create(str(tmp_path / "flat.tif"), 4, 4, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((200.0, 0.5, 0, 22.0, 0, -0.5))  # longitudes written 0 to 360
    ds.GetRasterBand(1).WriteArray(np.tile(np.arange(4.0), (4, 1)))
    ds = None
    kept = crs.import_geoid(tmp_path / "flat.tif")
    assert crs.geoid_label(kept) == "flat"
    assert crs.geoid_height(-159.25, 21.0, kept) == 1.0  # -159.25 is 200.75
    try:
        crs.geoid_height(10.0, 21.0, kept)
    except ValueError as exc:
        assert "doesn't cover" in str(exc)
    else:
        raise AssertionError("outside the grid")
