"""The report describes the calibration as it was run, and says what has changed since."""

from photogrammetry.core import gpsshift, report, report_html
from photogrammetry.core.changes import snapshot
from photogrammetry.core.project import (CameraResult, GroundPoint, Photo, PointResult, Project,
                                         ROLE_CHECK, ROLE_CONTROL, ROLE_OFF)


def _project():
    points = [GroundPoint(f"C{i}", i * 10, i, 0, ROLE_CONTROL) for i in range(3)]
    points.append(GroundPoint("K1", 40, 4, 0, ROLE_CHECK))
    project = Project(points=points, photos=[Photo("a.jpg"), Photo("b.jpg")])
    project.results.points = {p.name: PointResult([p.e + 0.03, p.n, p.z + 0.02]) for p in points}
    project.results.cameras = [CameraResult(n, True, [0, 0, 0], [0, 0, 0])
                               for n in ("a.jpg", "b.jpg")]
    project.results.used = snapshot(project)
    return project


def _errors(project, role):
    return {r.name: r.error.round(3).tolist() for r in report.point_rows(project, role)}


def test_relabelled_and_moved_points_are_reported_as_calibrated():
    project = _project()
    control, check = _errors(project, ROLE_CONTROL), _errors(project, ROLE_CHECK)
    project.points[0].role = ROLE_CHECK
    project.points[1].e += 5
    project.points[3].role = ROLE_OFF
    assert _errors(project, ROLE_CONTROL) == control and _errors(project, ROLE_CHECK) == check
    html = report_html.render(project)
    assert "Out of date" in html and "C0, C1, K1" in html


def test_a_deleted_point_and_a_photo_turned_off_are_named():
    project = _project()
    assert "Out of date" not in report_html.render(project)
    del project.points[3]
    assert list(_errors(project, ROLE_CHECK)) == ["K1"]
    project.photos[1].enabled = False
    html = report_html.render(project)
    assert "which photos are turned on" in html and "K1" in html


def test_points_not_used_are_listed():
    project = _project()
    project.points.append(GroundPoint("X9", 1, 1, 0, ROLE_OFF))
    project.points.append(GroundPoint("N7", 2, 2, 0, ROLE_CHECK))
    project.results.used = snapshot(project)
    html = report_html._not_used(project)
    assert "X9" in html and "Turned off" in html and "Marked on 0 photos" in html


def test_missing_base_pole_is_noted():
    project = _project()
    foot = 1200 / 3937
    shift = gpsshift.Shift(0, 0, -1.8 / foot, 0.0, None, True, 3 / foot, True)
    note = gpsshift.height_note(project, shift)
    assert "D-RTK 2" in note and "below" in note
    assert gpsshift.height_note(project, gpsshift.Shift(0, 0, -0.5, 0.0, None, True,
                                                        3 / foot, True)) == ""


def test_epsg_in_another_unit_is_said():
    cs = _project().crs
    cs.kind, cs.epsg, cs.name, cs.unit = "projected", 26961, "NAD83 / Hawaii zone 1", "us-ft"
    assert "is the metre version" in report_html._system(cs, " (EPSG:26961)")
    cs.unit = "m"
    assert report_html._system(cs, " (EPSG:26961)").endswith("(EPSG:26961)")
