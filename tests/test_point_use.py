import numpy as np

from photogrammetry.core import changes, report
from photogrammetry.core.project import GroundPoint, PointResult, Project
from photogrammetry.pipeline import align


def _project(*uses):
    project = Project()
    for i, use in enumerate(uses):
        p = GroundPoint(str(i), 100.0 * i, 50.0, 10.0, use=use)
        project.points.append(p)
        project.results.points[p.name] = PointResult((p.e + 0.03, p.n + 0.04, p.z + 0.1), 3, 0.5)
    return project


def test_an_unused_half_is_left_out_of_the_figures():
    project = _project("both", "position", "height")
    assert np.allclose(report.rms_off(project, "control"), (0.05, 0.1))
    rows = report.point_rows(project, "control")
    assert np.isnan(rows[1].error[2]) and np.isnan(rows[2].error[0])
    stats = report.axis_stats([r.error for r in rows])
    assert np.allclose(stats.rms, (0.03, 0.04, 0.1))


def test_older_projects_are_unchanged_and_a_new_choice_is_noticed():
    project = _project("both")
    before = align.fingerprint(project)
    project.results.used = changes.snapshot(project)
    assert len(project.results.used["0"]["at"]) == 6 and not changes.changed_points(project)
    project.points[0].use = "height"
    assert align.fingerprint(project) != before
    assert changes.changed_points(project) == [("0", 0, 0)]
    assert changes.as_calibrated(project).points[0].use == "both"


def test_the_choice_is_saved(tmp_path):
    project = _project("position")
    project.save(tmp_path / "a.pxlc")
    assert Project.load(tmp_path / "a.pxlc").points[0].use == "position"


def test_a_half_left_out_of_test_control_does_not_count():
    misses = {n: np.array([0.01, 0.0, 0.01]) for n in "abcd"}
    misses["e"] = np.array([0.2, 0.0, np.nan])
    assert align.judge(misses, 0.006) == ["e"]


def test_the_report_says_why_a_point_is_off_and_has_no_error():
    from photogrammetry.core import report_html
    project = _project()
    project.points.append(GroundPoint("103", 1.0, 2.0, 3.0, role="off", reason="Paint <worn>"))
    text = report_html._not_used(project)
    assert "Turned off: Paint &lt;worn&gt;. No error: marked on 0 photos; 2 are needed" in text
