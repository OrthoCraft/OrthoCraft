"""The Orthomosaic step's settings and extra files."""

import numpy as np
from osgeo import gdal, ogr, osr

from photogrammetry.core.options import OrthoOptions, ortho_changed
from photogrammetry.core.project import Project
from photogrammetry.pipeline import outputs


def _wkt():
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(6628)
    return srs.ExportToWkt()


def _sample(east, north):
    """A gentle slope with a 6 m high building on it."""
    E, N = np.meshgrid(east, north)
    z = 0.05 * E
    z[(E > 30) & (E < 45) & (N > 30) & (N < 45)] += 6.0
    return z, np.ones(E.shape, bool)


def test_ground_model_takes_the_building_off():
    z, _, _ = outputs.grid(_sample, (0, 0), (80, 80), 0.5)
    bare = outputs.ground(z, 0.5, 1.0)
    east = (np.arange(z.shape[1]) + 0.5) * 0.5
    assert np.abs(bare - 0.05 * east).max() < 0.4


def test_contours_and_their_files(tmp_path):
    z, west, north = outputs.grid(lambda e, n: (np.tile(0.1 * e, (len(n), 1)),
                                                np.ones((len(n), len(e)), bool)),
                                  (0, 0), (100, 50), 1.0)
    lines = outputs.contours(z, west, north, 1.0, 0.0, 1.0, 5)
    assert sorted({h for h, _ in lines}) == [float(h) for h in range(1, 10)]
    for height, points in lines:
        assert np.abs(points[:, 0] - height * 10).max() < 0.01
    outputs.save_shp(tmp_path / "c.shp", lines, _wkt())
    outputs.save_dxf(tmp_path / "c.dxf", lines, 0.0, 1.0, "us-ft")
    outputs.save_pdf(tmp_path / "c.pdf", lines, 0.0, 1.0, "us-ft")
    assert ogr.Open(str(tmp_path / "c.shp")).GetLayer().GetFeatureCount() == len(lines)
    import ezdxf

    drawn = ezdxf.readfile(tmp_path / "c.dxf").modelspace()
    assert sorted(e.dxf.elevation for e in drawn) == sorted(h for h, _ in lines)
    assert (tmp_path / "c.pdf").read_bytes().startswith(b"%PDF")


def test_write_makes_what_is_asked(tmp_path):
    import laspy

    ds = gdal.GetDriverByName("GTiff").Create(str(tmp_path / "orthomosaic.tif"), 600, 600, 4,
                                              gdal.GDT_Byte, ["ALPHA=YES", "TFW=YES"])
    ds.SetGeoTransform((0, 0.1, 0, 60, 0, -0.1))
    ds.SetProjection(_wkt())
    ds.GetRasterBand(1).Fill(100)
    alpha = np.full((600, 600), 255, np.uint8)
    alpha[:, :100] = 0
    ds.GetRasterBand(4).WriteArray(alpha)
    ds = None
    options = OrthoOptions(opaque=True, tiles=True, grid_xyz=True, grid_las=True, grid_laz=True,
                           dtm=True, contour_shp=True, contour_dxf=True, contour_pdf=True,
                           grid_spacing=2.0, contour_resolution=1.0, contour_vertices=2)
    made = outputs.write(options, tmp_path, _sample, (0, 0), (60, 60), 0.1, _wkt(), 1.0, "m",
                         lambda f, m: None)
    for name in made:
        assert (tmp_path / name).exists(), name
    assert len(made) == 9
    assert laspy.read(tmp_path / "grid_dsm.laz").header.point_count == 900
    flat = gdal.Open(str(tmp_path / "orthomosaic_no_transparency.tif"))
    assert flat.RasterCount == 3
    assert flat.GetRasterBand(1).ReadAsArray()[0, 0] == 255
    assert list((tmp_path / "tiles").rglob("*.kml"))
    outputs.resample(tmp_path / "orthomosaic.tif", 0.3)
    assert gdal.Open(str(tmp_path / "orthomosaic.tif")).RasterXSize == 200


def test_ortho_settings_are_saved_and_compared():
    project = Project()
    assert not ortho_changed(project)
    options = OrthoOptions.of(project)
    options.smoothing = "sharp"
    options.store(project)
    assert OrthoOptions.of(project).smoothing == "sharp"
    project.settings["ortho_used"] = dict(project.settings["ortho"], smoothing="medium")
    assert ortho_changed(project)


def test_the_dense_surface_keeps_a_slanted_roof_edge_sharp(tmp_path):
    import laspy
    from photogrammetry.pipeline import densesurface

    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 12, (2, 400_000))
    z = np.where(y > 4 + 0.4 * x, 104.0, 100.0)  # a building edge across the cells
    las = laspy.LasData(laspy.LasHeader(point_format=0, version="1.2"))
    las.header.scales = [0.001] * 3
    las.x, las.y, las.z = x, y, z
    las.write(str(tmp_path / "dense.las"))
    grid, trusted, cell, low, high = densesurface.build(
        tmp_path / "dense.las", np.zeros(3), 1.0, np.empty((0, 3)), 6.0)
    columns = np.arange(int((1 - low[0]) / cell), int((11 - low[0]) / cell))
    rows = [int(np.argmax(grid[int((1 - low[1]) / cell):, i] > 102)) for i in columns]
    edge = np.array(rows) * cell + low[1] + int((1 - low[1]) / cell) * cell
    off = edge - (4 + 0.4 * (low[0] + (columns + 0.5) * cell))
    assert np.std(off) < 0.03 and abs(off.mean()) < 0.08
    values = grid[int((1 - low[1]) / cell):int((11 - low[1]) / cell), columns]
    assert np.mean((np.abs(values - 100) < 0.01) | (np.abs(values - 104) < 0.01)) > 0.999


def test_the_surface_model_is_let_go_before_it_is_remade(tmp_path):
    from photogrammetry.core.raster import write_geotiff
    from photogrammetry.ui.state import AppState

    dsm = tmp_path / "dsm.tif"
    write_geotiff(str(dsm), np.ones((8, 8), np.float32), 0.0, 8.0, 1.0, 6628, -9999)
    state = AppState()
    state.project.products.dsm = str(dsm)
    assert state.elevation(4, 4) == 1.0  # now held open
    state.rewriting = True
    state.release_files.emit()
    assert state.elevation(4, 4) is None
    dsm.unlink()  # Windows refuses this while anything has it open


def test_lens_shading_is_told_apart_from_each_photos_brightness():
    from photogrammetry.pipeline import ortho

    rng = np.random.default_rng(3)
    point = rng.integers(0, 3000, 40000)
    cam = rng.integers(0, 12, 40000)
    out = rng.random(40000)
    ground = rng.uniform(60, 200, (3000, 3))[point]
    bright = rng.uniform(-0.1, 0.1, 12)
    colour = ground * np.exp(bright[cam] - 0.2 * out)[:, None]
    gain, falloff = ortho._solve_light(point, cam, colour, out, 12)
    assert abs(falloff.sum() + 0.2) < 0.03
    assert np.std(np.log(gain[:, 0]) + bright) < 0.01


def test_a_car_is_drawn_from_one_photo():
    from photogrammetry.pipeline.objects import Objects

    ground = np.zeros((400, 400))
    ground[50:80, 50:90] = 1.5  # a car, 1.5 by 2 m at 5 cm nodes
    ground[200:, 200:] = 6.0  # a 10 m building, too large to count
    things = Objects(ground, np.ones(ground.shape, bool), 0.05)
    assert things.count == 1
    wing = np.zeros((800, 800))
    wing[0:700, 0:700], wing[300:340, 700:760] = 6.0, 6.0  # a 2 m wing of a 35 m building
    assert Objects(wing, np.ones(wing.shape, bool), 0.05).count == 0
    window = slice(0, 400), slice(0, 400)
    seen = np.ones(ground.shape, bool)
    half = seen.copy()
    half[:, 70:] = False  # a photo that only has half the car, however well
    things.offer(0, window, np.full(ground.shape, 0.5), seen)
    things.offer(1, window, np.full(ground.shape, 0.9), seen)
    things.offer(2, window, np.full(ground.shape, 1.0), half)
    weight = np.full(ground.shape, 0.5, np.float32)
    assert things.weigh(1, window, weight, seen)[65, 70] == 1.0
    assert things.weigh(0, window, weight, seen)[65, 70] == 0.0
    assert things.weigh(0, window, weight, seen)[20, 20] == 0.5


def test_the_surface_is_read_where_the_points_stand(tmp_path):
    from osgeo import gdal

    from photogrammetry.core import densereport
    from photogrammetry.core.project import GroundPoint

    made = gdal.GetDriverByName("GTiff").Create(str(tmp_path / "d.tif"), 10, 10, 1, gdal.GDT_Float32)
    made.SetGeoTransform((100, 1, 0, 210, 0, -1))
    made.GetRasterBand(1).WriteArray(np.arange(100, dtype=np.float32).reshape(10, 10))
    made = None
    inside, outside = GroundPoint("a", 1, 2, 0), GroundPoint("b", 1, 2, 0)
    inside.e, inside.n, outside.e, outside.n = 103.5, 208.5, 500, 500
    found = densereport.sample_raster(tmp_path / "d.tif", [inside, outside])
    assert [v for _, v in found] == [13.0, None]


def test_an_old_contour_file_is_called_out(tmp_path):
    import os

    from photogrammetry.core import deliverables
    from photogrammetry.core.project import Project

    for name in ("contours.pdf", "dsm.tif"):
        (tmp_path / name).write_bytes(b"x")
    os.utime(tmp_path / "contours.pdf", (1_000_000, 1_000_000))
    project = Project()
    project.products.dsm = str(tmp_path / "dsm.tif")
    notes = {f.name: f.note for f in deliverables.files(project)}
    assert notes["Contours (PDF)"] == "Left from an earlier run" and notes["Surface model"] == ""


def test_contour_lines_are_drawn_where_the_ground_is(tmp_path):
    from types import SimpleNamespace

    import ezdxf

    from photogrammetry.core.options import OrthoOptions
    from photogrammetry.pipeline import outputs

    def sample(east, north):  # an even slope to the east, 1 in 10
        e, n = np.meshgrid(east, north)
        return e / 10, np.ones(e.shape, bool)

    options = OrthoOptions(contour_dxf=True, contour_interval=1.0, contour_resolution=3.0)
    outputs.write(options, tmp_path, sample, (0.0, 0.0), (101.0, 101.0), 0.1, "", 0.3048,
                  "ft", lambda f, m: None)
    lines = ezdxf.readfile(tmp_path / "contours.dxf").modelspace().query("LWPOLYLINE")
    off = [abs(x / 10 - line.dxf.elevation) for line in lines
           for x, y in line.get_points("xy") if 10 < x < 90]
    assert off and max(off) < 0.02
