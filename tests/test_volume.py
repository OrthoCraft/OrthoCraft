import numpy as np
import pytest
from osgeo import gdal, osr

from photogrammetry.core import volume


def _surface(path, z, cell=0.1, west=500_000.0, north=2_000_000.0):
    ds = gdal.GetDriverByName("GTiff").Create(str(path), z.shape[1], z.shape[0], 1, gdal.GDT_Float32)
    ds.SetGeoTransform((west, cell, 0, north, 0, -cell))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32605)
    ds.SetProjection(srs.ExportToWkt())
    ds.GetRasterBand(1).SetNoDataValue(-9999)
    ds.GetRasterBand(1).WriteArray(z.astype(np.float32))
    return str(path)


def test_a_box_on_sloping_ground(tmp_path):
    y, x = np.mgrid[0:200, 0:200] * 0.1 + 0.05
    z = 100 + 0.1 * x  # ground sloping one in ten
    z[50:150, 50:150] += 2  # a 10 x 10 box, 2 high
    dsm = _surface(tmp_path / "dsm.tif", z)
    w, n = 500_000.0, 2_000_000.0
    around = [(w + 4, n - 4), (w + 16, n - 4), (w + 16, n - 16), (w + 4, n - 16)]
    found = volume.measure(dsm, around)
    assert found.area == pytest.approx(144) and found.perimeter == pytest.approx(48)
    assert found.cut == pytest.approx(200, rel=0.02) and found.fill == pytest.approx(0, abs=1)
    assert found.surface > 144 and found.missing == 0
    level = volume.measure(dsm, around, volume.BASE_LEVEL, 101.0)
    assert level.net == pytest.approx(float((z[40:160, 40:160] - 101).sum()) * 0.01, rel=0.02)
    low = volume.measure(dsm, around, volume.BASE_LOWEST)
    assert low.cut > found.cut and low.low == low.high


def test_without_a_surface_model_only_the_flat_figures(tmp_path):
    found = volume.measure("", [(0, 0), (10, 0), (10, 5)])
    assert found.area == 25 and found.cut is None and found.why
    out = tmp_path / "m.csv"
    volume.export_csv(out, [("Pile 1", "Ground at the Edges", found)], "us-ft")
    assert "Pile 1,25.00" in out.read_text(encoding="utf-8-sig")
