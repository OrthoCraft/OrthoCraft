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


def test_strips_and_an_outline_off_the_model(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:200, 0:200] * 0.1
    dsm = _surface(tmp_path / "dsm.tif", 50 + 0.2 * x + rng.random((200, 200)))
    w, n = 500_000.0, 2_000_000.0
    around = [(w + 2, n - 3), (w + 17, n - 5), (w + 15, n - 18), (w + 4, n - 14)]
    whole = volume.measure(dsm, around)
    monkeypatch.setattr(volume, "STRIP", 7)
    parts = volume.measure(dsm, around)
    for name in ("cut", "fill", "surface", "low", "high", "missing"):
        assert getattr(parts, name) == pytest.approx(getattr(whole, name), rel=1e-6), name
    half = [(w - 5, n - 5), (w + 5, n - 5), (w + 5, n - 15), (w - 5, n - 15)]
    off = volume.measure(dsm, half, volume.BASE_LEVEL, 0.0)
    assert off.missing == pytest.approx(0.5, abs=0.01)
    assert off.cut == pytest.approx(50 * 51, rel=0.05)  # only the half that is covered


def test_an_old_dense_cloud_never_passes(monkeypatch):
    from types import SimpleNamespace

    from photogrammetry.core import report, report_html
    from photogrammetry.core.changes import DENSE_STALE

    monkeypatch.setattr(report_html, "_cloud_heights",
                        lambda *_: report.Check("Dense cloud heights", report.PASS, "fine"))
    old = SimpleNamespace(settings={DENSE_STALE: True})
    assert report_html._dense_check(old, None).status == report.WARN
    assert report_html._dense_check(SimpleNamespace(settings={}), None).status == report.PASS
