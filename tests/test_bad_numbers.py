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
