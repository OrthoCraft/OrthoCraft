import math

import pytest

from photogrammetry.core import asprs, report_html
from photogrammetry.core.changes import DENSE_STALE
from photogrammetry.core.project import CameraResult, GroundPoint, PointResult, Project


def _project(count=2, off=(0.03, 0.04, 0.02), acc=0.02):
    project = Project(points=[GroundPoint(f"C{i}", i, 0, 0, "check", acc, acc)
                              for i in range(count)])
    project.crs.unit = "m"
    project.results.points = {f"C{i}": PointResult([i + off[0], off[1], off[2]])
                              for i in range(count)}
    project.results.cameras = [CameraResult("a", True, [0, 0, 0], [0, 0, 0])]
    return project


def test_accuracy_matches_the_standards_own_examples():
    # Table 7.4 and section C.8: fit and survey error combined.
    for fit, survey, product in ((1, 2, 2.24), (7.5, 2, 7.76), (10, 2, 10.20), (1, 3, 3.16)):
        assert asprs.Tested(30, fit, survey, None).rmse == pytest.approx(product, abs=0.005)
    # Annex D's five checkpoints, in metres.
    east = (-0.140, -0.100, 0.017, -0.070, 0.130)
    north = (-0.070, -0.100, -0.070, 0.150, 0.120)
    up = (-0.071, 0.010, 0.102, -0.100, 0.087)
    project = _project(5, acc=1e-9)
    for i, off in enumerate(zip(east, north, up)):
        project.results.points[f"C{i}"] = PointResult([i + off[0], off[1], off[2]])
    a = asprs.assess(project)
    assert a.horizontal.rmse == pytest.approx(14.7, abs=0.1)
    assert a.vertical.rmse == pytest.approx(8.1, abs=0.1)
    figures = dict(asprs.statistics(a.rows))
    assert figures["Standard deviation"] == pytest.approx([0.108, 0.119, 0.091], abs=0.001)
    assert figures["Mean"] == pytest.approx([-0.033, 0.006, 0.006], abs=0.001)


def test_units_and_three_dimensions():
    project = _project(off=(0.3, 0.4, 0.2), acc=0.05)
    project.crs.unit = "us-ft"
    a = asprs.assess(project)
    foot = 100 * 1200 / 3937
    assert a.horizontal.fit == pytest.approx(0.5 * foot)
    assert a.horizontal.survey == pytest.approx(0.05 * math.sqrt(2) * foot)  # E and N
    assert a.rmse_3d == pytest.approx(foot * math.sqrt(0.25 + 0.04 + 3 * 0.05 ** 2))
    assert a.starting


def test_statement_follows_the_count_and_the_class():
    few, many = asprs.Tested(29, 3, 2, 5), asprs.Tested(30, 3, 2, 5)
    assert "using ONLY 29 checkpoints" in asprs.statement(few, False, "This data set")
    assert "tested to meet" not in asprs.statement(few, False, "This data set")
    assert "was tested to meet" in asprs.statement(many, True, "This data set")
    assert asprs.statement(asprs.Tested(30, 5, 2, 5), False, "This data set") is None
    assert asprs.statement(asprs.Tested(30, 3, 2, None), False, "This data set") is None


def test_only_independent_points_and_a_current_cloud_count():
    project = _project(3)
    project.points.append(GroundPoint("K", 9, 9, 9))
    project.results.points["K"] = PointResult([99, 99, 99])
    project.results.used = {"C0": {"at": ["control", 0, 0, 0, 0.02, 0.02]}}
    a = asprs.assess(project, {"C1": 0.05, "C2": None})
    assert a.held == ["C0"] and [r[0] for r in a.rows] == ["C1", "C2"]
    assert a.horizontal.count == 2 and a.vertical.count == 1
    assert a.vertical.fit == pytest.approx(5)
    project.settings[DENSE_STALE] = True
    assert asprs.assess(project, {"C1": 0.05, "C2": None}).vertical is None


def test_concerns():
    project = _project(off=(0.2, 0, 0.001))
    asprs.set_class(project, "h", 3.0)
    asprs.set_class(project, "v", 5.0)
    a = asprs.assess(project)
    text = " ".join(a.horizontal.concerns)
    assert "at most half the class" in text and "25%" in text and "blunder" in text
    assert a.vertical.concerns == []


def test_report_section():
    project = _project()
    html = report_html._asprs(project, None)
    assert "no horizontal accuracy class was set" in html
    asprs.set_class(project, "h", 10.0)
    asprs.set_class(project, "v", 1.0)
    html = report_html._asprs(project, None)
    assert "10 cm RMSE<sub>H</sub> Horizontal Positional Accuracy Class" in html
    assert "No vertical statement" in html
    project.results.simulated = True
    assert "tested as required" not in report_html._asprs(project, None)
    assert "Accuracy was not tested" in report_html._asprs(Project(), None)


def test_a_height_only_point_does_not_spoil_the_figures():
    rows = [("1", 0.1, 0.2, 0.3), ("2", -0.1, 0.0, None), ("3", None, None, 0.1)]
    for _, values in asprs.statistics(rows):
        assert all(v is None or v == v for v in values)
