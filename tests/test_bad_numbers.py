import pytest

from photogrammetry.core import gcp, tiffexport


def test_points_that_are_not_numbers_are_left_out():
    rows = [["1", "5", "6", "7"], ["2", "nan", "6", "7"], ["3", "5", "inf", "7"]]
    points, problems = gcp.parse(rows, ("name", "e", "n", "z"))
    assert [p.name for p in points] == ["1"] and len(problems) == 2


@pytest.mark.parametrize("kind, value, ok", [
    ("int16", -32767, True), ("int16", -99999, False), ("int16", float("nan"), False),
    ("int16", -9999.5, False), ("int32", -99999, True), ("float32", float("nan"), True),
    ("float32", float("inf"), False)])
def test_no_data_value_must_fit_the_file(kind, value, ok):
    options = tiffexport.Options(kind=kind, nodata=value)
    if ok:
        tiffexport._check_nodata(options)
    else:
        with pytest.raises(ValueError):
            tiffexport._check_nodata(options)


def test_renaming_a_calibrated_point_is_not_a_change():
    from photogrammetry.core.changes import changed_points, rename_point, snapshot
    from photogrammetry.core.project import GroundPoint, Project

    point = GroundPoint("C1", 1.0, 2.0, 3.0)
    project = Project("t", points=[point])
    project.results.used = snapshot(project)
    rename_point(project, point, "C-1")
    assert point.name == "C-1" and changed_points(project) == []


def test_a_mark_two_photos_could_take_is_left_out(tmp_path):
    from photogrammetry.core.project import GroundPoint, Photo, Project

    photos = [Photo(str(tmp_path / part / "DCIM" / "a.jpg")) for part in ("one", "two")]
    project = Project("t", photos=photos, points=[GroundPoint("C1", 1.0, 2.0, 3.0)])
    marks = tmp_path / "marks.txt"
    marks.write_text("a.jpg,C1,10,20,3,E:/moved/DCIM\n", encoding="utf-8")
    added, left_out = gcp.import_marks(project, marks)
    assert added == 0 and left_out and not project.points[0].marks
