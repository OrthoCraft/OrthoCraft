import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
from xml.etree import ElementTree

import laspy
import numpy as np
import pytest

from photogrammetry.core import breaklines, classedit, classes, model3d, pointlod
from photogrammetry.core.project import KIND_LINE, Feature, Layer, Project
from photogrammetry.pipeline import outputs


@pytest.fixture
def cloud(tmp_path):
    """A 100 x 100 ft slope of ground with a box of building above its middle."""
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 100, (60_000, 2))
    z = 10 + xy[:, 0] / 10
    code = np.full(len(xy), classes.GROUND, np.uint8)
    roof = (np.abs(xy - 50) < 10).all(axis=1)
    z[roof], code[roof] = 30, classes.BUILDING
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales, header.offsets = [0.001] * 3, [1000, 2000, 0]
    las = laspy.LasData(header)
    las.x, las.y, las.z = xy[:, 0] + 1000, xy[:, 1] + 2000, z
    las.red = las.green = las.blue = np.full(len(xy), 30_000)
    path = tmp_path / "dense.las"
    las.write(path)
    np.savez_compressed(classes.file_of(path), stamp=classes.stamp(path), classes=code,
                        figures=json.dumps({"counts": {}}))
    return path, code


def test_points_remember_where_they_are_in_the_file(cloud):
    path, code = cloud
    model = model3d.load(path)
    assert np.array_equal(model.cls, code[model.order])


def looking_down():
    """Clip space for a 200 x 200 view of the 100 ft square: two pixels a foot."""
    return np.array([[0.02, 0, 0, -1], [0, 0.02, 0, -1], [0, 0, 0.001, 0], [0, 0, 0, 1]])


def select(model, outline, hidden=()):
    return classedit.select(np.asarray(model.data.points), model.tiles, model.cls,
                            looking_down(), (200, 200), outline, hidden)


def test_select_takes_what_is_inside_the_outline(cloud):
    model = model3d.load(cloud[0])
    xyz = np.asarray(model.data.points)
    found = select(model, [(0, 200), (40, 200), (40, 160), (0, 160)])  # the SW 20 x 20 ft
    inside = np.flatnonzero((xyz[:, 0] < 20) & (xyz[:, 1] < 20))
    assert len(found) == pytest.approx(len(inside), rel=0.08)
    assert xyz[found, :2].max() < 20.6
    middle = [(70, 130), (130, 130), (130, 70), (70, 70)]
    assert len(select(model, middle)) > 0
    hidden = select(model, middle, hidden={classes.BUILDING})
    assert not (model.cls[hidden] == classes.BUILDING).any()


def test_edits_are_saved_undone_and_redone(cloud):
    path, code = cloud
    model = model3d.load(path)
    edits = classedit.Edits(model, path)
    roof = np.flatnonzero(model.cls == classes.BUILDING)
    index, before, after = edits.set(roof, classes.UNCLASSIFIED)
    assert len(index) == len(roof) and (before == classes.BUILDING).all()
    edits.wait()

    def saved():
        with np.load(classes.file_of(path)) as held:
            return held["classes"], json.loads(str(held["figures"]))

    now, figures = saved()
    assert not (now == classes.BUILDING).any() and figures["edited"]
    assert figures["counts"]["1"] == len(roof)
    assert model.saved_mtime == classes.file_of(path).stat().st_mtime
    with np.load(path.with_name("dense_classes_auto.npz")) as held:
        assert np.array_equal(held["classes"], code)
    edits.undo()
    edits.wait()
    assert np.array_equal(saved()[0], code)
    edits.redo()
    edits.wait()
    again = model3d.load(path)  # from the kept view, with the classes as they are now
    assert again.cls is not None and not (again.cls == classes.BUILDING).any()
    assert np.array_equal(again.cls, saved()[0][again.order])


def test_ground_and_contours_follow_the_edits(cloud):
    path, _ = cloud
    model = model3d.load(path)
    xyz = np.asarray(model.data.points)
    ground = classedit.Ground(xyz, model.cls, "us-ft")
    lines = ground.contours(model.origin, 2.0)
    assert sorted({h for h, _ in lines}) == pytest.approx([12, 14, 16, 18], abs=2.01)
    for height, points in lines:  # z = 10 + x / 10: each contour runs north at its x
        assert np.median(points[:, 0]) - 1000 == pytest.approx((height - 10) * 10, abs=1.5)
    total, count = ground.total.copy(), ground.count.copy()
    west = np.flatnonzero((xyz[:, 0] < 30) & (model.cls == classes.GROUND))
    edits = classedit.Edits(model, path)
    ground.changed(*edits.set(west, classes.NOISE))
    assert np.isnan(ground.grid()[:, :28]).all()
    assert ground.count.sum() == count.sum() - len(west)
    ground.changed(*edits.undo())
    assert np.array_equal(ground.count, count) and np.allclose(ground.total, total)
    edits.wait()


def test_surface_carries_across_a_car(cloud):
    model = model3d.load(cloud[0])
    xyz = np.asarray(model.data.points)
    car = (np.abs(xyz[:, 0] - 20) < 7) & (np.abs(xyz[:, 1] - 20) < 3)
    model.cls[car] = classes.UNCLASSIFIED
    ground = classedit.Ground(xyz, model.cls, "ft")
    points, faces = ground.surface(model.origin, 2.0)
    middle = points[faces].mean(axis=1) - [1000, 2000, 0]
    over = (np.abs(middle[:, 0] - 20) < 5) & (np.abs(middle[:, 1] - 20) < 2)
    assert over.sum() >= 5  # no hole where the car was
    assert middle[over, 2] == pytest.approx(10 + middle[over, 0] / 10, abs=0.15)


def test_surface_has_no_holes_and_reads_back_in_landxml(cloud, tmp_path):
    model = model3d.load(cloud[0])
    ground = classedit.Ground(np.asarray(model.data.points), model.cls, "ft")
    points, faces = ground.surface(model.origin, 2.0)

    a, b, c = (points[faces[:, i]] for i in range(3))
    first, second = b - a, c - a
    turn = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    assert (turn > 0).all()  # all anticlockwise from above
    assert np.array_equal(np.unique(faces), np.arange(len(points)))

    middle = (a + b + c) / 3 - [1000, 2000, 0]
    under = (np.abs(middle[:, :2] - 50) < 8).all(axis=1)  # where the building stands
    assert under.sum() > 50
    assert middle[under, 2] == pytest.approx(10 + middle[under, 0] / 10, abs=0.15)
    inside = (points[:, 0] > 1005) & (points[:, 0] < 1035)
    assert points[inside, 2] == pytest.approx(10 + (points[inside, 0] - 1000) / 10, abs=0.1)
    assert turn.sum() / 2 == pytest.approx(100 * 100, rel=0.08)

    path = tmp_path / "ground.xml"
    outputs.save_landxml(path, points, faces, "us-ft", 'A & "B" ground')
    root = ElementTree.parse(path).getroot()
    ns = {"x": "http://www.landxml.org/schema/LandXML-1.2"}
    assert root.find("x:Units/x:Imperial", ns).get("linearUnit") == "USSurveyFoot"
    assert root.find("x:Surfaces/x:Surface", ns).get("name") == 'A & "B" ground'
    listed = root.findall(".//x:P", ns)
    assert len(listed) == len(points) and len(root.findall(".//x:F", ns)) == len(faces)
    north, east, height = (float(v) for v in listed[0].text.split())
    assert [east, north, height] == pytest.approx(points[0], abs=1e-3)
    assert [int(v) - 1 for v in root.find(".//x:F", ns).text.split()] == faces[0].tolist()


def sides(faces):
    return {tuple(sorted(pair)) for f in faces.tolist() for pair in zip(f, f[1:] + f[:1])}


def follows(points, faces, a, b):
    """True when the line from a to b (project coordinates) is made of triangle sides."""
    along = np.subtract(b, a)
    off = points[:, :2] - a
    t = off @ along / (along @ along)
    cross = np.abs(off[:, 0] * along[1] - off[:, 1] * along[0]) / np.hypot(*along)
    on = np.flatnonzero((cross < 1e-6) & (t > -1e-9) & (t < 1 + 1e-9))
    on = on[np.argsort(t[on])]
    have = sides(faces)
    return len(on) > 1 and all(tuple(sorted((i, j))) in have
                               for i, j in zip(on[:-1].tolist(), on[1:].tolist()))


def test_surface_keeps_to_breaklines(cloud, tmp_path):
    model = model3d.load(cloud[0])
    ground = classedit.Ground(np.asarray(model.data.points), model.cls, "ft")
    project = Project()
    project.crs.unit = "ft"
    project.layers.append(Layer("WALL", "#ffffff", breakline=True))
    project.features = [
        Feature("WALL", KIND_LINE, [[1010, 2013, 15], [1090, 2027, 15]]),
        Feature("BREAKLINE", KIND_LINE, [[1030, 2016.5, 15], [1030, 2080, 16]]),  # ends on it
        Feature("WALL", KIND_LINE, [[1060, 2080, 12], [1070, 2085, None]]),
        Feature("CURB", KIND_LINE, [[1005, 2005, 30], [1095, 2005, 30]]),  # not a breakline
    ]
    lines, without = breaklines.lines_of(project)
    assert len(lines) == 2 and without == 1

    points, faces, missed = ground.surface(model.origin, 2.0, lines)
    assert missed == 0
    assert follows(points, faces, [1010, 2013], [1090, 2027])
    assert follows(points, faces, [1030, 2016.5], [1030, 2080])
    middle = points[(np.abs(points[:, 0] - 1030) < 1e-6) & (np.abs(points[:, 1] - 2048.25) < 1)]
    assert len(middle) and middle[:, 2] == pytest.approx(15.5, abs=0.02)
    assert points[:, 2].max() < 25  # the curb's heights stayed out
    a, b, c = (points[faces[:, i]] for i in range(3))
    turn = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    assert turn.sum() / 2 == pytest.approx(100 * 100, rel=0.08)

    path = tmp_path / "ground.xml"
    outputs.save_landxml(path, points, faces, "ft", "ground", lines)
    ns = {"x": "http://www.landxml.org/schema/LandXML-1.2"}
    surface = ElementTree.parse(path).getroot().find("x:Surfaces/x:Surface", ns)
    assert [child.tag.split("}")[1] for child in surface] == ["SourceData", "Definition"]
    first = surface.find(".//x:Breakline/x:PntList3D", ns).text.split()
    assert [float(v) for v in first[:3]] == [2013, 1010, 15]


def test_older_projects_treat_the_breakline_layer_as_one(tmp_path):
    project = Project()
    path = tmp_path / "old.pgproj"
    project.save(path)
    data = json.loads(path.read_text())
    for layer in data["layers"]:
        del layer["breakline"]
    path.write_text(json.dumps(data))
    assert [x.name for x in Project.load(path).layers if x.breakline] == ["BREAKLINE"]


def test_exported_contours_are_as_smooth_as_the_drawn_ones():
    """Contours cut from the exported TIN, as Civil 3D does it, on a bumpy slope."""
    from photogrammetry.core import contours

    rng = np.random.default_rng(7)
    x, y = rng.uniform(0, 120, 60_000), rng.uniform(0, 120, 60_000)
    z = 0.08 * x + 0.3 * np.sin(y / 9) + rng.normal(0, 0.12, len(x))
    xyz = np.column_stack([x, y, z]).astype(np.float32)
    ground = classedit.Ground(xyz, np.full(len(x), classes.GROUND, np.uint8), "us-ft")

    def turning(made):
        total = length = 0.0
        for _, xy in contours.of_tin(made[0], made[1], 1.0):
            step = np.diff(xy, axis=0)
            angle = np.arctan2(step[:, 1], step[:, 0])
            total += np.abs((np.diff(angle) + np.pi) % (2 * np.pi) - np.pi).sum()
            length += np.hypot(*step.T).sum()
        return total / length

    origin = np.zeros(3)
    raw = ground.surface(origin, 2.0)
    calm = ground.calm_surface(origin, 2.0, smoothing="Light")
    assert turning(calm) < 0.7 * turning(raw)
    assert len(ground.calm_surface(origin, 2.0)[0]) == len(raw[0])  # Off leaves it alone
