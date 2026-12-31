import json

import laspy
import numpy as np
import pytest
from osgeo import gdal, ogr
from PySide6.QtWidgets import QApplication

from photogrammetry.core import coverage, crs, geotags, gpsshift, lenses, report, report_html
from photogrammetry.core.heights import CloudHeights
from photogrammetry.core.options import OrthoOptions, ortho_changed
from photogrammetry.core.photos import unfixed
from photogrammetry.core.project import (UNITS, CameraResult, GroundPoint, Photo, PointResult,
                                         Project)
from photogrammetry.pipeline import align, mosaic_edit, ortho

FOOT = UNITS["us-ft"]
SITE = np.array([(x, y) for x in range(0, 101, 10) for y in range(0, 101, 10)], float)


# Check point coverage ----------------------------------------------------

def test_well_spread_check_points_raise_nothing():
    assert coverage.concerns([(15, 15), (85, 15), (50, 50), (15, 85), (85, 85)], SITE) == []
    line = np.column_stack([np.arange(0, 1000, 10.0), np.tile([0, 20.0], 50)])  # a road
    assert coverage.concerns([(x, 10) for x in range(50, 1000, 180)], line) == []
    turned = SITE @ [[0.8, 0.6], [-0.6, 0.8]]
    assert coverage.concerns(np.array([(15, 15), (85, 15), (50, 50), (15, 85), (85, 85.0)])
                             @ [[0.8, 0.6], [-0.6, 0.8]], turned) == []


def test_fifteen_points_along_one_edge():
    why = " ".join(coverage.concerns([(2, y) for y in np.linspace(2, 98, 15)], SITE))
    assert "none on the east side" in why and "one line" in why and "only" not in why


def _checked(checks, control=()):
    project = Project(points=[GroundPoint(f"K{i}", *xy, 0, "check") for i, xy in enumerate(checks)]
                      + [GroundPoint(f"C{i}", *xy, 0) for i, xy in enumerate(control)])
    r = project.results
    r.cameras = [CameraResult(str(i), True, [x, y, 50], [x, y, 50]) for i, (x, y) in enumerate(SITE)]
    r.points = {p.name: PointResult([p.e, p.n, p.z], 5) for p in project.points}
    r.gsd = 0.1
    return project


def test_a_ring_of_control_does_not_hide_three_checks_in_a_corner():
    ring = [(0, 0), (50, 0), (100, 0), (100, 50), (100, 100), (50, 100), (0, 100), (0, 50)]
    project = _checked([(5, 5), (12, 5), (5, 12)], ring)
    found = next(c for c in report.quality_checks(project) if c.title == "Check points")
    assert found.status == report.WARN
    assert "only 3 check points" in found.detail and "bunched" in found.detail
    assert "east or north" in found.detail


def test_one_perfect_check_point_is_not_a_plain_pass():
    project = _checked([(50, 50)])
    project.settings["asprs"] = {"h": 5, "v": 5}
    found = next(c for c in report.quality_checks(project) if c.title == "Check points")
    assert found.status == report.WARN and "only 1 check point," in found.detail
    good = _checked([(15, 15), (85, 15), (50, 50), (15, 85), (85, 85)])
    assert next(c for c in report.quality_checks(good) if c.title == "Check points").status == report.PASS
    good.results.points["K0"].computed[2] = 50  # coverage never softens a failure
    assert next(c for c in report.quality_checks(good) if c.title == "Check points").status == report.FAIL


# GPS shift ---------------------------------------------------------------

def _shifted(unit, geoid="", lon=-155.858, lat=19.949, extra=(0, 0, 0)):
    system = crs.projected(26961, unit=unit)
    system.geoid = geoid
    e, n = crs.from_lonlat(system, lon, lat)
    project = Project(crs=system, photos=[Photo("a.jpg", lat, lon, 100, acc_h=0.01, acc_v=0.02,
                                                rtk_flag=50)])
    project.results.cameras = [CameraResult("a.jpg", True, [e, n, 0], [e, n, 0])]
    undulation = 0 if geoid else crs.geoid_height(lon, lat)
    project.results.shift = [(a + b) / UNITS[unit] for a, b in zip(extra, (0, 0, undulation))]
    project.results.geoid = geoid
    return project


@pytest.mark.parametrize("unit", ["m", "us-ft"])
def test_the_geoid_explains_the_height_shift_in_either_unit(unit):
    s = gpsshift.assess(_shifted(unit))
    assert s.unexplained == pytest.approx(0, abs=1e-6)
    assert s.height * UNITS[unit] == pytest.approx(20.8, abs=0.5)  # Fairmont: 68.3 ft
    assert not s.large_height and not s.large_horizontal
    s = gpsshift.assess(_shifted(unit, extra=(3, 4, 6)))
    assert s.horizontal * UNITS[unit] == pytest.approx(5)
    assert s.unexplained * UNITS[unit] == pytest.approx(6)
    assert s.large_height and s.large_horizontal
    assert any(c.title == "GPS shift" for c in report.quality_checks(_shifted(unit, extra=(3, 4, 6))))


def test_a_geoid_already_applied_is_not_expected_twice():
    s = gpsshift.assess(_shifted("us-ft", crs.GEOID))
    assert s.expected == 0 and s.unexplained == pytest.approx(0) and not s.large_height
    changed = _shifted("us-ft")  # calibrated with it off, then turned on
    changed.crs.geoid = crs.GEOID
    assert not gpsshift.assess(changed).applied


def test_without_a_geoid_height_the_height_is_shown_but_not_judged():
    project = _shifted("us-ft", crs.GEOID)
    project.results.geoid = ""
    project.crs.geoid = ""
    project.results.cameras[0].computed = [*crs.from_lonlat(project.crs, -120, 40), 0]
    project.results.shift = [0, 0, 500]
    s = gpsshift.assess(project)
    assert s.geoid is None and s.unexplained is None and not s.large_height
    assert "isn't judged" in report_html._shift(project)


# Photo positions ---------------------------------------------------------

def _photos(flag=16):
    return [Photo(f"C:/none/DJI_20250101_{i:04d}_x_{i:04d}.jpg", 19.9, -155.8, 100, acc_h=0.9,
                  acc_v=2.6, rtk_flag=flag) for i in (1, 2, 3)]


def test_a_position_table_is_trusted_by_its_own_accuracy(tmp_path):
    photos = _photos()
    assert align._tag_sigma(photos, "high")[0].tolist() == [0.9, 0.9, 2.6]
    table = tmp_path / "ppk.csv"
    table.write_text("name,lat,lon,alt,acc_h,acc_v\n"
                     + "".join(f"{p.name},19.95,-155.85,120,0.02,0.03\n" for p in photos))
    tags, _ = geotags.read(table, photos)
    geotags.apply(photos, tags, "table")
    assert align._tag_sigma(photos, "high") == pytest.approx(np.array([[0.02, 0.02, 0.03]] * 3))
    assert not unfixed(photos)
    assert {(p.source, p.rtk_flag, p.replaced_flag) for p in photos} == {("table", None, 16)}


def test_a_table_without_accuracy_does_not_keep_the_old_one(tmp_path):
    photos = _photos(50)
    table = tmp_path / "ppk.csv"
    table.write_text("name,lat,lon,alt\n" + "".join(f"{p.name},19.95,-155.85,120\n" for p in photos))
    tags, _ = geotags.read(table, photos)
    geotags.apply(photos, tags, "table", (0.03, 0.05))
    assert {(p.acc_h, p.acc_v) for p in photos} == {(0.03, 0.05)}
    geotags.apply(photos, tags, "table")
    assert {(p.acc_h, p.acc_v) for p in photos} == {(None, None)}
    assert align._tag_sigma(photos, "high")[0].tolist() == [2, 2, 4]


def test_mrk_lines_carry_their_own_fix(tmp_path):
    photos = _photos()
    line = ("{}\t166867.4\t[2387]\t  -185,N\t  -526,E\t   323,V\t19.94933100,Lat\t-155.85826496,Lon"
            "\t122.458,Ellh\t0.010609, 0.008856, 0.022970\t{}\n")
    path = tmp_path / "x_Timestamp.MRK"
    path.write_text(line.format(1, "50,Q") + line.format(2, "16,Q") + line.format(3, ""))
    tags, _ = geotags.read(path, photos)
    geotags.apply(photos, tags, "mrk")
    assert [p.rtk_flag for p in photos] == [50, 16, None]
    assert unfixed(photos) == [photos[1]]  # unknown is not called unfixed, nor counted as fixed
    project = Project(crs=crs.projected(26961), photos=photos)
    words = report_html._sources(project)
    assert "DJI .MRK file" in words and "3 of the loaded positions replaced" in words
    project.save(tmp_path / "p.pgproj")
    assert [p.source for p in Project.load(tmp_path / "p.pgproj").photos] == ["mrk"] * 3


def test_the_dialog_asks_for_accuracy_and_clear_forgets_the_source(tmp_path, monkeypatch):
    from photogrammetry.ui import image_properties as ui

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui.QMessageBox, "information", lambda *a: None)
    photos = _photos()
    dialog = ui.ImagePropertiesDialog(Project(photos=photos), photos, adding=False)
    table = tmp_path / "ppk.csv"
    table.write_text("name,lat,lon,alt\n" + "".join(f"{p.name},19.95,-155.85,120\n" for p in photos))
    monkeypatch.setattr(dialog, "_ask_accuracy", lambda *a: None)
    dialog.load_geotags(str(table))
    assert dialog.photos[0].source == "" and dialog.photos[0].lat == 19.9  # cancelled: untouched
    monkeypatch.setattr(dialog, "_ask_accuracy", lambda *a: (0.03, 0.05))
    dialog.load_geotags(str(table))
    assert (dialog.photos[0].source, dialog.photos[0].acc_h) == ("table", 0.03)
    dialog.table.item(1, ui.LAT).setText("19.96")
    assert (dialog.photos[1].source, dialog.photos[1].acc_h) == ("typed", None)
    dialog._clear()
    assert {(p.source, p.rtk_flag, p.replaced_flag, p.lat) for p in dialog.photos} == {
        ("", None, None, None)}
    app.processEvents()


# Lenses ------------------------------------------------------------------

def test_lenses_are_told_apart_by_serial_number():
    def photo(serial, camera="DJI ZenmuseP1"):
        return Photo("x.jpg", camera=camera, width=8192, height=5460, focal_35=35, serial=serial)
    group, start = lenses.group([photo("camera 1")] * 3)
    assert group == [0, 0, 0] and len(start) == 1
    assert start[0][0] == 8197.0  # the P1 with its 35 mm lens is known
    assert lenses.group([photo("camera 1"), photo("camera 2"), photo("camera 1")])[0] == [0, 1, 0]
    assert lenses.group([photo(""), photo("")])[0] == [0, 0]
    assert lenses.group([photo(""), photo("", "Other")])[0] == [0, 1]


# Hidden ground -----------------------------------------------------------

@pytest.mark.parametrize("shown", [True, False])
def test_the_record_of_hidden_ground_matches_the_picture(tmp_path, shown):
    ground = np.zeros((61, 61), np.float32)
    ground[20:40, 20:35] = 8  # a building
    unseen = np.zeros_like(ground, bool)
    unseen[22:38, 35:42] = True
    size = 60 * ortho.STEP
    mosaic = np.full((size, size, 3), 120, np.uint8)
    filled = ortho._fill_hidden(mosaic, ground, unseen, 8)
    assert len(filled) == 1
    path, record = tmp_path / "o.tif", tmp_path / mosaic_edit.FILLED
    corner, cell = np.array([1_600_000.0, 200_000.0]), 0.05
    wkt = ""
    ortho._save_mosaic(path, mosaic, np.ones_like(ground, bool), corner, cell, wkt,
                       lambda f: None, () if shown else filled)
    ortho._save_filled(record, filled, corner, cell, 26961, shown)
    data = json.loads(record.read_text())
    assert {f["properties"]["made"] for f in data["features"]} == {"filled ground"}
    # Burn the record back in: it must cover exactly the pixels that were filled.
    source = ogr.GetDriverByName("MEM").CreateDataSource("")
    layer = source.CreateLayer("x", None, ogr.wkbPolygon)
    for f in data["features"]:
        made = ogr.Feature(layer.GetLayerDefn())
        made.SetGeometry(ogr.CreateGeometryFromJson(json.dumps(f["geometry"])))
        layer.CreateFeature(made)
    burnt = gdal.GetDriverByName("MEM").Create("", size, size, 1, gdal.GDT_Byte)
    burnt.SetGeoTransform((corner[0], cell, 0, corner[1], 0, -cell))
    gdal.RasterizeLayer(burnt, [1], layer, burn_values=[1])
    recorded = burnt.ReadAsArray() == 1
    picture = gdal.Open(str(path))
    alpha = picture.GetRasterBand(4).ReadAsArray()
    assert recorded.sum() > 1000
    if shown:
        assert (alpha == 255).all()
    else:
        assert np.array_equal(alpha == 0, recorded)


def test_an_older_orthomosaic_is_not_out_of_date_for_a_new_setting():
    project = Project()
    OrthoOptions().store(project)
    used = dict(project.settings["ortho"])
    used.pop("fill_hidden")
    project.settings["ortho_used"] = used
    assert not ortho_changed(project)
    project.settings["ortho"]["fill_hidden"] = False
    assert ortho_changed(project)


# Curbs and ramps ---------------------------------------------------------

def _cloud(path, height, unit="us-ft"):
    """Points every 2 cm over 6 x 6 m, with 5 mm of noise; height(x, y) in metres."""
    x, y = (a.ravel() for a in np.meshgrid(np.arange(0, 6, 0.02), np.arange(0, 6, 0.02)))
    z = height(x, y) + np.random.default_rng(1).normal(0, 0.005, len(x))
    cloud = laspy.LasData(laspy.LasHeader(point_format=2, version="1.2"))
    cloud.header.scales = [0.0001] * 3
    k = UNITS[unit]
    cloud.x, cloud.y, cloud.z = x / k, y / k, z / k
    cloud.write(path)
    return CloudHeights(path, unit)


@pytest.mark.parametrize("unit", ["m", "us-ft"])
def test_a_six_inch_curb_is_noticed_and_ramps_are_not(tmp_path, unit):
    k, curb = UNITS[unit], 0.1524
    at = lambda grid, x, y=3.0: grid.step(x / k, y / k)
    flat = _cloud(tmp_path / "a.las", lambda x, y: 0.02 * x, unit)
    step = _cloud(tmp_path / "b.las", lambda x, y: np.where(x > 3, curb, 0) + 0.02 * y, unit)
    ramp = _cloud(tmp_path / "c.las", lambda x, y: x / 12, unit)  # the steepest wheelchair ramp
    bank = _cloud(tmp_path / "d.las", lambda x, y: x / 2, unit)  # 2 to 1
    both = _cloud(tmp_path / "e.las", lambda x, y: np.where(x > 3, curb, 0) + y / 12, unit)
    spots = np.linspace(2.93, 3.07, 8)
    for grid in (step, both):
        found = [at(grid, x, y) for x in spots for y in (2.5, 3.02, 3.41)]
        assert None not in found
        assert max(found) * k == pytest.approx(curb, abs=0.03)
        assert at(grid, 2.5) is None and at(grid, 3.5) is None
    for grid in (flat, ramp, bank):
        assert [at(grid, x) for x in np.linspace(1, 5, 60)] == [None] * 60


def test_the_warning_never_changes_or_blocks_the_point(tmp_path):
    from photogrammetry.ui.state import AppState

    QApplication.instance() or QApplication([])
    state, said = AppState(), []
    state.message.connect(said.append)
    state.heights = _cloud(tmp_path / "b.las", lambda x, y: np.where(x > 3, 0.1524, 0))
    state.snap, state.tool = True, "point"
    for x in (3.0, 1.0):
        z, ok = state.height_at(x / FOOT, 3 / FOOT)
        state.add_vertex(x / FOOT, 3 / FOOT, z, state.height_source())
        assert ok and state.project.features[-1].vertices[0][2] == z
    assert len(state.project.features) == 2
    assert len(said) == 1 and "top or the bottom" in said[0]


def test_the_p1_starts_from_its_known_focal_length():
    p1 = Photo(path="a.jpg", width=8192, height=5460, camera="DJI ZenmuseP1",
               focal_35=35.0, serial="camera 1")
    assert lenses.starting(p1)[0] == 8197.0
    other = Photo(path="b.jpg", width=8192, height=5460, camera="DJI ZenmuseP1",
                  focal_35=24.0, serial="camera 1")
    assert lenses.known_focal(other) is None


def test_a_running_steps_log_line_is_updated_in_place(tmp_path):
    from photogrammetry.core.log import INFO, Log

    log = Log(tmp_path / "p.pxlc")
    log.add(INFO, "Finding features: 1 of 9 photos.")
    log.amend(log.entries[-1], "Finding features: 9 of 9 photos.")
    log.add(INFO, "Matching photos.")
    again = Log(tmp_path / "p.pxlc")
    assert [e.message for e in again.entries] == ["Finding features: 9 of 9 photos.", "Matching photos."]


def test_placing_reports_which_part_it_is_on():
    from photogrammetry.pipeline import sfm

    heard = []
    follow = sfm.placing_follower(lambda *a: heard.append(a))
    for line in ("=== Running track establishment ===", "Established 5 tracks",
                 "=== Running global positioning ===",
                 "iter      cost      cost_change  |gradient|",
                 "  12  2.866004e+01    1.00e+01    1.50e+02   2.11e+01"):
        follow(line)
    assert heard == [(2, 4, "linking the matches", None), (3, 4, "positioning the cameras", 0),
                     (3, 4, "positioning the cameras", 12)]


def test_auto_mark_compares_with_photos_facing_the_same_way_first():
    from photogrammetry.pipeline import automark

    def facing(degrees):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        return (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), None, None)

    cams = {"new": facing(180), "out": facing(0), "back": facing(178), "back2": facing(-175)}
    assert automark._alike_first(cams, "new", ["out", "back", "back2"]) == ["back", "back2", "out"]


def test_photo_marks_go_out_and_come_back(tmp_path):
    from photogrammetry.core import gcp
    from photogrammetry.core.project import GroundPoint, Photo, Project

    project = Project()
    project.photos = [Photo(path=str(tmp_path / "flight" / f"{n}.jpg"), width=100, height=80)
                      for n in "ab"]
    a, b = (p.path for p in project.photos)
    point = GroundPoint("101", 0, 0, 0, marks={a: [10.5, 20.25], b: [30.0, 40.0]}, auto=[b])
    project.points = [point]
    out = tmp_path / "marks.csv"
    assert gcp.export_marks(project, out) == 2
    point.marks, point.auto = {}, []
    out = out.rename(tmp_path / "marks.txt")
    out.write_text(out.read_text() + "a.jpg,999,1,1,3.0,x\nz.jpg,101,1,1,3.0,x\n")
    added, left_out = gcp.import_marks(project, out)
    assert added == 2 and left_out == ["1 with no such point", "1 with no such photo"]
    assert point.marks == {a: [10.5, 20.25], b: [30.0, 40.0]} and point.auto == [b]

    # A line without "auto", whose photos were in another folder.
    out.write_text("a.jpg,101,11.2500,22.5000,3.0000,E:/elsewhere/photos\n")
    assert gcp.import_marks(project, out) == (1, []) and point.marks[a] == [11.25, 22.5]
