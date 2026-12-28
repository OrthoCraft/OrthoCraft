import json

import laspy
import numpy as np
import pytest

from photogrammetry.core import classes as C
from photogrammetry.core.project import KIND_POLYGON, Feature, GroundPoint, Project, CoordinateSystem
from photogrammetry.pipeline import classify

RNG = np.random.default_rng(3)


def _box(west, south, wide, deep, z, step=0.1):
    x, y = np.meshgrid(np.arange(west, west + wide, step), np.arange(south, south + deep, step))
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, float(z))])


def _scene():
    """A 40 m lot with a 12 m building 4 m high and a car, as (points, what each one is)."""
    lot = _box(0, 0, 40, 40, 0)
    roof_at = (lot[:, 0] >= 5) & (lot[:, 0] < 17) & (lot[:, 1] >= 5) & (lot[:, 1] < 17)
    car_at = (lot[:, 0] >= 28) & (lot[:, 0] < 30) & (lot[:, 1] >= 28) & (lot[:, 1] < 32)
    lot, roof, car = lot[~(roof_at | car_at)], lot[roof_at] + (0, 0, 4), lot[car_at] + (0, 0, 1.5)
    what = np.repeat([C.GROUND, C.BUILDING, C.UNCLASSIFIED], [len(lot), len(roof), len(car)])
    xyz = np.vstack([lot, roof, car])
    xyz[:, 2] += RNG.normal(0, 0.005, len(xyz))
    return xyz, what.astype(np.uint8)


def test_rules_keep_buildings_and_drop_cars():
    xyz, what = _scene()
    guess = what.copy()
    guess[what == C.UNCLASSIFIED] = C.BUILDING  # a car taken for a building
    middle = (abs(xyz[:, 0] - 11) < 2) & (abs(xyz[:, 1] - 11) < 2) & (what == C.BUILDING)
    guess[middle] = C.UNCLASSIFIED  # the middle of the roof missed
    above = classify.heights_above(xyz, what == C.GROUND)
    out = classify.buildings(xyz, guess, above)
    assert (out[what == C.BUILDING] == C.BUILDING).mean() > 0.99
    assert (out[what == C.UNCLASSIFIED] == C.UNCLASSIFIED).all()
    assert (out[what == C.GROUND] == C.GROUND).all()


def test_vegetation_is_split_by_height():
    given = np.array([C.HIGH, C.HIGH, C.HIGH, C.GROUND], np.uint8)
    out = classify.vegetation(given, np.array([0.2, 1.0, 5.0, 5.0]))
    assert out.tolist() == [C.LOW, C.MEDIUM, C.HIGH, C.GROUND]


def test_check_map_marks_gaps_and_disagreement():
    xyz = np.array([[0.1, 0.1, 0], [0.7, 0.1, 0], [1.2, 0.1, 0]])
    got = classify.check_map(xyz, np.array([True, False, True]), np.array([True, False, False]))
    assert got[0].tolist() == [0, classify.CHECK_GAP, classify.CHECK_DIFFER]


def _project(tmp_path, xyz):
    project = Project(crs=CoordinateSystem(kind="projected", epsg=26961, unit="m"))
    path = tmp_path / "dense.las"
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales = [0.001] * 3
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz.T
    las.red = las.green = las.blue = np.full(len(xyz), 30000, np.uint16)
    las.write(str(path))
    project.products.dense = str(path)
    project.points = [GroundPoint("1", 35.0, 5.0, 0.0, role="check")]
    return project, path


def _outline(layer, west, south, east, north):
    return Feature(layer, KIND_POLYGON,
                   [[west, south, 0], [east, south, 0], [east, north, 0], [west, north, 0]])


def test_an_outline_has_the_last_word():
    xyz, what = _scene()
    project = Project(crs=CoordinateSystem(kind="projected", epsg=26961, unit="m"))
    project.features = [_outline("SET OTHER", 3, 3, 19, 19), _outline("SET GROUND", 27, 27, 31, 33)]
    above = classify.heights_above(xyz, what == C.GROUND)
    out = classify.by_hand(project, xyz, what, above, np.zeros(3), 1.0)
    assert (out[what == C.BUILDING] == C.UNCLASSIFIED).all()
    assert (out[what == C.GROUND] == C.GROUND).all()
    car = what == C.UNCLASSIFIED
    assert (out[car] == C.GROUND).all()  # the lowest surface inside that outline


@pytest.mark.skipif(classify.folder() is None, reason="the classification tools aren't installed")
def test_a_whole_run(tmp_path):
    xyz, what = _scene()
    project, path = _project(tmp_path, xyz)
    before = path.read_bytes()
    figures = classify.run(project)
    found = C.load(project)[0]
    assert path.read_bytes() == before  # the cloud itself is left alone
    assert (found[what == C.GROUND] == C.GROUND).mean() > 0.98
    assert (found[what == C.BUILDING] == C.BUILDING).mean() > 0.9
    assert (found[what == C.UNCLASSIFIED] != C.GROUND).mean() > 0.9
    assert figures["shots"][0]["share"] > 0.99 and abs(figures["shots"][0]["off"]) < 0.02
    assert sum(figures["counts"].values()) == len(xyz)

    z = C.ground_grid(project, 0.0, 40.0, 0.5, (80, 80))
    assert np.isnan(z[58, 22])  # under the building, at (11, 11)
    assert abs(z[10, 70]) < 0.02
    classify.save_las(project, tmp_path / "classified.las")
    assert (np.asarray(laspy.read(tmp_path / "classified.las").classification) == found).all()
    path.write_bytes(before + b" ")  # a new cloud
    assert C.load(project) is None


def test_outlines_on_set_layers_stay_out_of_the_cloud_without_one(tmp_path):
    xyz, what = _scene()
    project, _ = _project(tmp_path, xyz)
    assert C.load(project) is None and C.ground_grid(project, 0, 40, 1, (40, 40)) is None


def test_viewer_reads_classes_and_leaves_out_those_turned_off(tmp_path):
    import json

    from photogrammetry.core import model3d
    from photogrammetry.ui import cloud_view

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = [0.001, 0.001, 0.001]
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.arange(10.0), np.zeros(10), np.arange(10.0)
    path = tmp_path / "dense.las"
    las.write(path)
    assert model3d.load(path).cls is None  # nothing classified yet
    want = np.array([2] * 6 + [6] * 4, np.uint8)
    np.savez(C.file_of(path), classes=want, stamp=C.stamp(path),
             figures=json.dumps({}))
    model = model3d.load(path)
    x = np.asarray(model.data.points)[:, 0]
    assert np.array_equal(model.cls, want[x.astype(int)])  # still on their own points
    assert model.intensity is None
    keep = cloud_view.shown(model, {C.BUILDING})
    assert sorted(x[keep]) == list(range(6))
    assert cloud_view.shown(model, set()) is None
    ground = cloud_view.colors(model, cloud_view.CLASSIFICATION, True)
    assert tuple(ground[x == 0][0]) == (170, 130, 85)
    assert cloud_view.colors(model, cloud_view.HEIGHT, True).shape == (10, 3)


def test_ground_follows_a_slope_and_leaves_a_low_pallet():
    x, y = [v.ravel() for v in np.meshgrid(np.arange(0, 20, 0.08), np.arange(0, 10, 0.08))]
    z = np.where(x > 10, (x - 10) * 0.3, 0.0)  # flat, then a bank
    pallet = (x > 4) & (x < 5.2) & (y > 4) & (y < 5)
    z = np.where(pallet, 0.2, z)
    xyz = np.stack([x, y, z], 1)
    csf = x < 12  # the cloth lost the bank, and took the pallet in
    ground = classify.refine_ground(xyz, csf)
    assert ground[(x > 13) & (x < 18)].mean() > 0.99  # the last metre is the edge of the cloud
    assert ground[pallet].mean() < 0.05
    assert ground[(x < 3)].all()


def test_viewer_keeps_the_prepared_dense_cloud(tmp_path):
    import threading

    from photogrammetry.core import model3d

    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales = [0.001, 0.001, 0.001]
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.random.default_rng(0).random((3, 5000)) * 10
    las.red = las.green = las.blue = np.arange(5000) * 13
    path = tmp_path / "dense.las"
    las.write(path)
    first = model3d.load(path)
    for t in threading.enumerate():
        if t is not threading.current_thread() and not t.daemon:
            t.join(10)
    assert model3d.view_file(path).exists()
    again = model3d.load(path)
    assert np.array_equal(again.data.points, first.data.points)
    assert np.array_equal(again.data.point_data["RGB"], first.data.point_data["RGB"])
    assert np.array_equal(again.tiles.start, first.tiles.start)
    assert model3d.view_file(tmp_path / "scan.las") is None  # other files are left alone


def test_either_button_of_a_class_pair_flips_it():
    from PySide6.QtWidgets import QApplication, QWidget

    from photogrammetry.ui import cloud_view

    QApplication.instance() or QApplication([])
    holder = QWidget()
    panel = cloud_view.CloudPanel(holder)
    off, on = panel.switches[C.GROUND]
    for button, hidden in ((on, True), (on, False), (off, True), (off, False)):
        button.click()
        assert (C.GROUND in panel.hidden_classes) == hidden
        assert off.isChecked() == hidden and on.isChecked() != hidden
    assert cloud_view.hidden_mask({C.GROUND, C.BUILDING}) == (1 << 2) | (1 << 6)


def test_class_switches_count_only_in_the_classification_view():
    from photogrammetry.core import classes
    from photogrammetry.ui import cloud_view

    off = {classes.GROUND, classes.NOISE}
    assert cloud_view.left_out(cloud_view.CLASSIFICATION, off) == off
    assert cloud_view.left_out(cloud_view.RGB, off) == {classes.NOISE}
    assert cloud_view.left_out(cloud_view.HEIGHT, {classes.GROUND}) == {classes.NOISE}


def test_a_wall_is_not_ground_but_a_bank_is():
    step = 0.05
    x, y = (a.ravel() for a in np.meshgrid(np.arange(0, 20, step), np.arange(0, 6, step)))
    z = np.where(x > 14, 1.0, 0.0)  # higher ground behind a step
    z[(x > 5) & (x < 5.4)] = 0.9  # a free-standing wall, 0.4 m thick
    xyz = np.column_stack([x, y, z])
    ground, roof = np.ones(len(x), bool), np.zeros(len(x), bool)
    wall = classify.walls(xyz, ground, roof)
    assert wall[(x > 5.05) & (x < 5.35)].all()
    lip = np.abs(x - 14) < 0.15  # the edge of the step itself may go
    assert not wall[((x < 4.8) | (x > 5.6)) & ~lip].any()
