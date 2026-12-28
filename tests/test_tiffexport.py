import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from osgeo import gdal, osr
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from photogrammetry.core import localshift, tiffexport as tx
from photogrammetry.core.project import KIND_LINE, Feature, Layer, Project, Products

gdal.UseExceptions()
WEST, NORTH = 1000.0, 2000.0


def system():
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(26961)
    return srs.ExportToWkt()


@pytest.fixture
def job(tmp_path):
    """A 400 x 300 orthomosaic (1 ft pixels) with a clear strip on the right and one small hole,
    and a DSM of the same size."""
    ortho = gdal.GetDriverByName("GTiff").Create(str(tmp_path / "ortho.tif"), 400, 300, 4,
                                                 gdal.GDT_Byte, ["ALPHA=YES"])
    ortho.SetGeoTransform((WEST, 1, 0, NORTH, 0, -1))
    ortho.SetProjection(system())
    a = np.zeros((4, 300, 400), np.uint8)
    a[0], a[1], a[2], a[3] = 200, 100, 40, 255
    a[:, :, 300:] = 0
    a[:, 100:104, 100:104] = 0
    ortho.WriteArray(a)
    ortho = None
    dsm = gdal.GetDriverByName("GTiff").Create(str(tmp_path / "dsm.tif"), 400, 300, 1,
                                               gdal.GDT_Float32)
    dsm.SetGeoTransform((WEST, 1, 0, NORTH, 0, -1))
    dsm.SetProjection(system())
    z = np.full((300, 400), 100.4, np.float32)
    z[:, 300:] = -9999
    z[100:104, 100:104] = -9999
    dsm.GetRasterBand(1).SetNoDataValue(-9999)
    dsm.GetRasterBand(1).WriteArray(z)
    dsm = None
    project = Project(name="job", products=Products(orthomosaic=str(tmp_path / "ortho.tif"),
                                                    dsm=str(tmp_path / "dsm.tif")))
    project.crs.unit = "us-ft"
    return project, tmp_path


def run(job, name="out.tif", source="ortho.tif", area=None, polygon=None, **options):
    project, folder = job
    written = tx.export(project, folder / source, folder / name, tx.Options(**options), area,
                        polygon)
    return written, gdal.Open(str(written[0]))


def test_plain_export_keeps_the_pixels_and_writes_side_files(job):
    before = (job[1] / "ortho.tif").read_bytes()
    written, ds = run(job)
    assert np.array_equal(ds.ReadAsArray(), gdal.Open(str(job[1] / "ortho.tif")).ReadAsArray())
    assert written[0].with_suffix(".tfw").exists() and written[0].with_suffix(".prj").exists()
    assert ds.GetRasterBand(1).GetBlockSize() == [256, 256]
    assert (job[1] / "ortho.tif").read_bytes() == before
    with pytest.raises(ValueError):
        run(job, name="ortho.tif")


@pytest.mark.parametrize("kind, bands, compression", [
    (tx.RGB, 4, "LZW"), (tx.RGB, 3, "JPEG"), (tx.PALETTE, 1, "DEFLATE"), (tx.MONO, 1, "NONE"),
    (tx.MULTI, 2, "NONE")])
def test_file_types_and_compression(job, kind, bands, compression):
    _, ds = run(job, kind=kind, bands=2, compression=compression, overviews=False, dpi=300)
    assert ds.RasterCount == bands
    got = ds.GetMetadataItem("COMPRESSION", "IMAGE_STRUCTURE")
    assert compression == "NONE" and got is None or compression in (got or "")
    assert ds.GetMetadataItem("TIFFTAG_XRESOLUTION") == "300"
    band = ds.GetRasterBand(1)
    if kind == tx.PALETTE:
        value = band.ReadAsArray(10, 10, 1, 1)[0, 0]
        assert band.GetRasterColorTable().GetColorEntry(int(value))[:3] == pytest.approx(
            (200, 100, 40), abs=8)
        assert band.ReadAsArray(350, 10, 1, 1)[0, 0] == band.GetNoDataValue() == 255
    if compression == "JPEG":  # transparency is kept as a mask
        assert band.GetMaskBand().ReadAsArray(350, 10, 1, 1)[0, 0] == 0
        assert band.GetMaskBand().ReadAsArray(10, 10, 1, 1)[0, 0] == 255


def test_white_background_spacing_and_bounds(job):
    _, ds = run(job, transparent=False, spacing=(2.0, 2.0), area=(1200, 1800, 1500, 1900))
    assert ds.RasterCount == 3
    assert ds.GetGeoTransform() == (1200, 2, 0, 1900, 0, -2)
    assert (ds.RasterXSize, ds.RasterYSize) == (100, 50)  # cut to the picture's east edge
    assert list(ds.ReadAsArray(10, 10, 1, 1)[:, 0, 0]) == pytest.approx([200, 100, 40], abs=2)
    assert list(ds.ReadAsArray(80, 10, 1, 1)[:, 0, 0]) == [255, 255, 255]


def test_crop_to_polygon_and_fill_small_gaps(job):
    triangle = [(1050, 1950), (1150, 1950), (1050, 1850)]
    _, ds = run(job, polygon=triangle)
    assert (ds.RasterXSize, ds.RasterYSize) == (100, 100)
    alpha = ds.GetRasterBand(4).ReadAsArray()
    assert alpha[10, 10] == 255 and alpha[90, 90] == 0
    _, ds = run(job, name="filled.tif", fill_gaps=True)
    assert ds.GetRasterBand(4).ReadAsArray(101, 101, 1, 1)[0, 0] == 255
    assert ds.GetRasterBand(1).ReadAsArray(101, 101, 1, 1)[0, 0] == pytest.approx(200, abs=2)
    assert ds.GetRasterBand(4).ReadAsArray(350, 10, 1, 1)[0, 0] == 0  # the background stays


def test_tiles_skip_the_empty_ones(job):
    written, ds = run(job, tiling=("pixels", 100, 300))
    assert [p.name for p in written] == ["out_r1_c1.tif", "out_r1_c2.tif", "out_r1_c3.tif"]
    assert gdal.Open(str(written[1])).GetGeoTransform()[0] == 1100
    written, _ = run(job, name="g.tif", tiling=("grid", 2, 2), skip_empty=False)
    assert len(written) == 4
    written, _ = run(job, name="f.tif", tiling=("ground", 200, 300))
    assert len(written) == 2


def test_linework_is_drawn_in_its_layer_colour(job):
    project, _ = job
    project.layers.append(Layer("CURB", "#ff7a1a"))
    project.features = [Feature("CURB", KIND_LINE, [[1010, 1950, None], [1290, 1950, None]],
                                [None])]
    _, ds = run(job, linework=True)
    assert list(ds.ReadAsArray(150, 50, 1, 1)[:3, 0, 0]) == [255, 122, 26]
    _, ds = run(job, name="bare.tif")
    assert list(ds.ReadAsArray(150, 50, 1, 1)[:3, 0, 0]) == [200, 100, 40]


@pytest.mark.parametrize("kind, want", [(tx.FLOAT32, 100.4 * 1200 / 3937),
                                        (tx.ELEV32, 31), (tx.ELEV16, 31)])
def test_heights_in_another_unit(job, kind, want):
    _, ds = run(job, source="dsm.tif", kind=kind, vertical="m", nodata=-32767)
    band = ds.GetRasterBand(1)
    assert band.GetNoDataValue() == -32767
    assert band.ReadAsArray(10, 10, 1, 1)[0, 0] == pytest.approx(want, abs=1e-4)
    assert band.ReadAsArray(350, 10, 1, 1)[0, 0] == -32767
    with pytest.raises(ValueError):
        run(job, name="x.tif", source="dsm.tif", kind=tx.RGB)


def test_window_and_drawing_a_box(job):
    app = QApplication.instance() or QApplication([])
    from photogrammetry.ui.map_page import MapPage
    from photogrammetry.ui.state import AppState

    project, folder = job
    state = AppState()
    page = MapPage(state)
    page.resize(900, 700)
    page.show()
    state.set_project(project, folder / "job.pgproj")
    assert page.export_button.isEnabled()
    page.export_button.click()
    window = page.export_window
    assert window.kind == tx.RGB and not window.type_buttons[tx.FLOAT32].isEnabled()
    assert [b.text() for b in window.compression._group.buttons()] == [
        "LZW", "Deflate (ZIP)", "JPEG", "None"]
    assert window.options().spacing is None and window.area() is None
    window.fixed.setChecked(True)  # 1:240 printed at 300 DPI is 0.8 inch a pixel
    assert window.options().spacing[0] == pytest.approx(240 / 300 * 0.0254 / (1200 / 3937), rel=1e-4)
    window.fixed.setChecked(False)
    window.x.setText("2")
    window.x.textEdited.emit("2")
    assert window.options().spacing == (2.0, 2.0)

    window.bound_buttons["box"].setChecked(True)
    window._draw()
    assert not window.isVisible() and page.map.cropping
    page.map.cropped.emit(tx.outline((1010.0, 1900.0, 1110.0, 1990.0)))
    assert window.isVisible() and not page.map.cropping
    assert window.boxed == tx.outline((1010, 1900, 1110, 1990))
    written = window.export_to(str(folder / "boxed.tif"))
    assert gdal.Open(str(written[0])).GetGeoTransform() == (1010, 2, 0, 1990, 0, -2)
    page.source.setCurrentIndex(1)  # the surface model gets the elevation choices
    page.export_button.click()
    assert page.export_window.kind == tx.FLOAT32
    assert page.export_window.options().vertical == "us-ft"


@pytest.mark.parametrize("turn", [0.0, 0.3])
def test_local_copy_takes_the_same_choices(job, turn):
    project, folder = job
    shift = localshift.Shift((1000.0, 2000.0), (5000.0, 9000.0), turn, 1.0)
    written = tx.export(project, folder / "ortho.tif", folder / "l.tif",
                        tx.Options(compression="LZW"), shift=shift)
    ds = gdal.Open(str(written[0]))
    assert ds.GetProjection() == "" and not written[0].with_suffix(".prj").exists()
    assert ds.GetMetadataItem("COMPRESSION", "IMAGE_STRUCTURE") == "LZW"
    gt = ds.GetGeoTransform()
    assert gt[2] == gt[4] == 0
    e, n = (float(v) for v in shift.apply(1150.5, 1850.5))  # a painted spot in the project
    at = (int((e - gt[0]) / gt[1]), int((n - gt[3]) / gt[5]))
    assert list(ds.ReadAsArray(*at, 1, 1)[:, 0, 0]) == pytest.approx([200, 100, 40, 255], abs=2)
    # An area typed in local coordinates cuts the local copy.
    cut = tx.export(project, folder / "ortho.tif", folder / "c.tif", tx.Options(),
                    area=(e - 10, n - 10, e + 10, n + 10), shift=shift)
    ds = gdal.Open(str(cut[0]))
    assert (ds.RasterXSize, ds.RasterYSize) == pytest.approx((20, 20), abs=1)


def test_save_as_local_opens_the_same_window(job, monkeypatch):
    app = QApplication.instance() or QApplication([])
    from PySide6.QtWidgets import QFileDialog

    from photogrammetry.ui.map_page import MapPage
    from photogrammetry.ui.state import AppState

    project, folder = job
    project.products.dsm = ""
    state = AppState()
    page = MapPage(state)
    page.show()
    state.set_project(project, folder / "job.pgproj")
    page.local_button.click()
    panel = page.local
    panel.use_points([["1", "5000", "9000", "100"]], ("name", "n", "e", "z"), "p.csv")
    page.map.located.emit(1100.0, 1900.0)
    panel.save_button.click()
    window = panel.window_
    assert window.isVisible() and window.export_button.text() == "Save as Local"
    assert window.area() is None
    window.compression.setCurrentIndex(window.compression.findData("DEFLATE"))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(folder))
    window.bound_buttons["box"].setChecked(True)
    window._draw()
    page.map.cropped.emit(tx.outline((1010.0, 1900.0, 1110.0, 1990.0)))
    window.export_button.click()
    out = gdal.Open(str(folder / "job local orthomosaic.tif"))
    assert (out.RasterXSize, out.RasterYSize) == (100, 90)
    assert out.GetMetadataItem("COMPRESSION", "IMAGE_STRUCTURE") == "DEFLATE"
    assert (folder / "job local shift.txt").exists() and not window.isVisible()


def test_bounds_drawn_on_the_map_fill_both_windows(job):
    app = QApplication.instance() or QApplication([])
    from photogrammetry.ui.map_page import MapPage
    from photogrammetry.ui.state import AppState

    project, folder = job
    project.products.dsm = ""
    state = AppState()
    page = MapPage(state)
    page.resize(900, 700)
    page.show()
    state.set_project(project, folder / "job.pgproj")
    assert page.bounds_button.isVisible() and not page.clear_bounds_button.isVisible()
    page.bounds_button.click()
    assert page.map.cropping
    page.map.cropped.emit(tx.outline((1010.0, 1900.0, 1110.0, 1990.0)))
    assert not page.map.cropping and page.clear_bounds_button.isVisible()
    assert project.settings["export_bounds"][0] == [1010.0, 1990.0]
    assert "export_bounds" not in project.settings.get("aoi", {})

    page.export_button.click()
    window = page.export_window
    assert window.bound == "box" and window.boxed == tx.outline((1010, 1900, 1110, 1990))

    page.local_button.click()
    panel = page.local
    panel.use_points([["1", "5000", "9000", "100"]], ("name", "n", "e", "z"), "p.csv")
    page.map.located.emit(1100.0, 1900.0)
    panel.save_button.click()
    local = panel.window_
    assert local.bound == "box" and local.boxed == tx.outline((1010, 1900, 1110, 1990))
    assert local.area() is None and local.typed["West"].text() != "1010.00"

    page.clear_bounds_button.click()
    assert "export_bounds" not in project.settings
    page.export_button.click()
    assert page.export_window.bound == "all"


def test_drawing_an_outline_point_by_point(job):
    app = QApplication.instance() or QApplication([])
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    from photogrammetry.ui.map_page import MapPage
    from photogrammetry.ui.state import AppState

    project, folder = job
    state = AppState()
    page = MapPage(state)
    page.resize(900, 700)
    page.show()
    state.set_project(project, folder / "job.pgproj")
    view = page.map
    left = Qt.MouseButton.LeftButton

    def click(e, n):
        QTest.mouseClick(view, left, pos=view.to_screen(e, n).toPoint())

    page.bounds_button.click()
    for spot in ((1050, 1950), (1150, 1950), (1100, 1900)):
        click(*spot)
    QTest.keyClick(view, Qt.Key.Key_Backspace)
    assert view.cropping and len(view.crop_points) == 2
    click(1050, 1850)
    page.grab()  # the half-drawn outline paints
    QTest.keyClick(view, Qt.Key.Key_Return)
    kept = project.settings["export_bounds"]
    assert not view.cropping and len(kept) == 3 and view.crop_points == []

    page.export_button.click()
    window = page.export_window
    written = window.export_to(str(folder / "shape.tif"))
    ds = gdal.Open(str(written[0]))
    alpha = ds.GetRasterBand(4).ReadAsArray()
    assert alpha.shape == pytest.approx((100, 100), abs=2)
    assert alpha[10, 10] == 255 and alpha[90, 90] == 0  # cut to the triangle

    page.bounds_button.click()  # closing on the first point, and by double-click
    for spot in ((1050, 1950), (1150, 1950), (1150, 1850), (1050, 1950)):
        click(*spot)
    assert not view.cropping and len(project.settings["export_bounds"]) == 3
    page.bounds_button.click()
    for spot in ((1010, 1990), (1200, 1990), (1200, 1800)):
        click(*spot)
    click(1010, 1800)  # a real double-click is a click, then the double-click event
    QTest.mouseDClick(view, left, pos=view.to_screen(1010, 1800).toPoint())
    assert not view.cropping and len(project.settings["export_bounds"]) == 4

    page.bounds_button.click()  # a drag still makes a rectangle
    a, b = view.to_screen(1020, 1980).toPoint(), view.to_screen(1120, 1880).toPoint()
    QTest.mousePress(view, left, pos=a)
    QTest.mouseMove(view, b)
    QTest.mouseRelease(view, left, pos=b)
    assert not view.cropping and len(project.settings["export_bounds"]) == 4
