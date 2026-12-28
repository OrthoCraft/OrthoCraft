import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ezdxf
import laspy
import numpy as np
import pytest
from osgeo import gdal, osr
from PySide6.QtWidgets import QApplication

from photogrammetry.core import localshift
from photogrammetry.core.project import KIND_LINE, Feature, Layer, Project, Products

gdal.UseExceptions()

# A job in State Plane sized numbers, and the local system it should end up in.
TURN, SCALE, UP = math.radians(14.5), 1.000085, -2.5
HERE, THERE = (1_640_900.0, 480_200.0), (5_000.0, 10_000.0)
TRUE = localshift.Shift(HERE, THERE, TURN, SCALE, UP)
SITE = [(1_640_850.0, 480_150.0, 20.0), (1_640_960.0, 480_170.0, 21.5),
        (1_640_900.0, 480_260.0, 19.0)]


def pairs(shift=TRUE):
    out = []
    for e, n, z in SITE:
        le, ln = shift.apply(e, n)
        out.append(((e, n, z), (float(le), float(ln), z + shift.up)))
    return out


def test_solve_finds_turn_scale_and_rise():
    found = localshift.solve(pairs(), rotate=True, scale="fit")
    assert found.turn == pytest.approx(TURN, abs=1e-9)
    assert found.scale == pytest.approx(SCALE, abs=1e-9)
    assert found.up == pytest.approx(UP)
    assert max(plan for plan, _ in localshift.misses(found, pairs())) < 1e-6


def test_shift_only_and_one_point():
    plain = localshift.Shift(HERE, THERE, up=3.0)
    for some in (pairs(plain), pairs(plain)[:1]):
        found = localshift.solve(some, rotate=False)
        assert (found.turn, found.scale, found.up) == (0.0, 1.0, pytest.approx(3.0))
        assert localshift.misses(found, some)[0][0] < 1e-6
    one = localshift.solve(pairs(plain)[:1], rotate=True, scale="fit", heights=False)
    assert (one.turn, one.scale, one.up) == (0.0, 1.0, 0.0)
    assert localshift.solve(pairs(), rotate=True, scale="typed", factor=1.5).scale == 1.5


def ortho(path):
    """100 x 60 pixels of 1 ft with one bright pixel, in State Plane."""
    ds = gdal.GetDriverByName("GTiff").Create(str(path), 100, 60, 4, gdal.GDT_Byte,
                                              ["TILED=YES", "COMPRESS=DEFLATE", "ALPHA=YES"])
    ds.SetGeoTransform((1_640_850.0, 1.0, 0, 480_230.0, 0, -1.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(26961)
    ds.SetProjection(srs.ExportToWkt())
    a = np.full((60, 100), 50, np.uint8)
    a[19:22, 69:72] = 250  # centred at column 70, row 20
    for i in range(1, 4):
        ds.GetRasterBand(i).WriteArray(a)
    ds.GetRasterBand(4).WriteArray(np.full((60, 100), 255, np.uint8))
    ds.BuildOverviews("AVERAGE", [2])
    ds = None
    return (1_640_850.0 + 70.5, 480_230.0 - 20.5)


def brightest(path):
    ds = gdal.Open(str(path))
    a = ds.GetRasterBand(1).ReadAsArray()
    row, col = np.nonzero(a > 150)
    w = a[row, col].astype(float)
    x0, dx, rx, y0, ry, dy = ds.GetGeoTransform()
    return (x0 + dx * np.average(col + 0.5, weights=w),
            y0 + dy * np.average(row + 0.5, weights=w), ds)


@pytest.mark.parametrize("turn", [0.0, TURN])
def test_orthomosaic_copy_lands_where_it_should(tmp_path, turn):
    spot = ortho(tmp_path / "ortho.tif")
    shift = localshift.Shift(HERE, THERE, turn, SCALE)
    before = (tmp_path / "ortho.tif").read_bytes()
    localshift.save_orthomosaic(tmp_path / "ortho.tif", tmp_path / "local.tif", shift,
                                lambda f, m: None)
    x, y, ds = brightest(tmp_path / "local.tif")
    assert (x, y) == pytest.approx(tuple(float(v) for v in shift.apply(*spot)), abs=0.5)
    assert ds.GetProjection() == ""  # local numbers must not claim to be State Plane
    gt = ds.GetGeoTransform()
    assert gt[2] == gt[4] == 0 and gt[1] == pytest.approx(SCALE)
    if not turn:  # the very same pixels
        assert np.array_equal(ds.ReadAsArray(), gdal.Open(str(tmp_path / "ortho.tif")).ReadAsArray())
    else:  # corners outside the turned picture stay clear
        assert ds.RasterCount == 4 and ds.GetRasterBand(4).ReadAsArray()[0, 0] == 0
    assert (tmp_path / "local.tfw").exists()
    assert (tmp_path / "ortho.tif").read_bytes() == before


def cloud(path):
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets, header.scales = [1_640_000, 480_000, 0], [0.001] * 3
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.array(SITE).T
    las.red = np.array([100, 200, 300], np.uint16)
    las.write(str(path))


def test_cloud_and_linework_copies(tmp_path):
    cloud(tmp_path / "dense.las")
    localshift.save_cloud(tmp_path / "dense.las", tmp_path / "local.las", TRUE,
                          np.array([2, 6, 1], np.uint8), lambda f, m: None)
    out = laspy.read(str(tmp_path / "local.las"))
    want = np.array([q for _, q in pairs()])
    assert np.abs(np.column_stack([out.x, out.y, out.z]) - want).max() < 0.002
    assert list(out.classification) == [2, 6, 1] and list(out.red) == [100, 200, 300]

    project = Project(name="t", features=[
        Feature("CURB", KIND_LINE, [list(p) for p in SITE[:2]], [None])])
    project.layers.append(Layer("CURB", "#ff7a1a"))
    localshift.save_linework(project, tmp_path / "lines.dxf", TRUE)
    line = next(iter(ezdxf.readfile(tmp_path / "lines.dxf").modelspace()))
    got = np.array([list(v.dxf.location) for v in line.vertices])
    assert np.abs(got - want[:2]).max() < 1e-6
    assert project.features[0].vertices[0] == list(SITE[0])  # the originals stay


def test_panel_locate_and_save(tmp_path):
    app = QApplication.instance() or QApplication([])
    from photogrammetry.ui.map_page import MapPage
    from photogrammetry.ui.state import AppState

    ortho(tmp_path / "ortho.tif")
    cloud(tmp_path / "dense.las")
    project = Project(name="job", products=Products(orthomosaic=str(tmp_path / "ortho.tif"),
                                                    dense=str(tmp_path / "dense.las")))
    project.crs.unit = "us-ft"
    state = AppState()
    page = MapPage(state)
    state.set_project(project, tmp_path / "job.pgproj")
    assert page.local_button.isEnabled()
    page.local_button.click()
    panel, view = page.local, page.map
    assert view.locating and not view.show_points
    rows = [[str(101 + i), f"{q[1]:.4f}", f"{q[0]:.4f}", f"{q[2]:.4f}"]
            for i, (_, q) in enumerate(pairs())]
    panel.use_points(rows, ("name", "n", "e", "z"), "local.csv")
    located = lambda: [panel.table.item(r, 1).text() for r in range(3)]
    assert located() == ["No", "No", "No"] and not panel.save_button.isEnabled()
    assert panel.save_button.text() == "Save as Local"
    for e, n, _ in SITE:  # the list moves on to the next point by itself
        view.located.emit(e, n)
    assert located() == ["Yes", "Yes", "Yes"] and panel.save_button.isEnabled()
    panel.scale.setCurrentIndex(1)
    panel._changed()
    assert panel.shift.turn == pytest.approx(TURN, abs=1e-6)
    assert panel.shift.up == pytest.approx(UP, abs=0.01)
    assert not panel.parts["linework"].isEnabled()
    written = panel.save_to(str(tmp_path))
    assert sorted(p.name for p in written) == ["job local dense cloud.las",
                                               "job local orthomosaic.tif",
                                               "job local shift.txt"]
    panel.clear(0)
    assert located()[0] == "No"
    panel.load()  # kept with the project
    assert located() == ["No", "Yes", "Yes"] and panel.scale.currentData() == "fit"
    page.local_button.click()
    assert not view.locating and view.show_points
