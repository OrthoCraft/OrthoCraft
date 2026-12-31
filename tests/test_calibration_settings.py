"""3/4 image scale, the nearest-neighbour count and placing on the graphics card."""
from types import SimpleNamespace

from photogrammetry.core.options import SCALES, CalibrationOptions, changed_since


def project_after(used, **now):
    project = SimpleNamespace(settings={}, results=SimpleNamespace(options=used))
    CalibrationOptions(**now).store(project)
    return project


def test_three_quarter_scale_is_offered():
    assert (0.75, "3/4") in SCALES


def test_what_needs_a_new_run():
    used = {"template": "oblique"}
    assert changed_since(project_after(used, template="oblique", gpu_placing=True)) == ""
    assert changed_since(project_after(used, template="oblique", neighbours=12)) == ""
    assert changed_since(project_after(used, template="oblique", neighbours_mode="custom")) == "run"


def test_neighbour_count_sets_the_pairs():
    from photogrammetry.core.project import Photo
    from photogrammetry.pipeline import align

    project = SimpleNamespace(points=[], crs=None)
    photos = [Photo(path=f"{i:03}.jpg") for i in range(60)]
    at = {p.path: (i % 10 * 10.0, i // 10 * 10.0, 100.0) for i, p in enumerate(photos)}
    before = align.crs_mod.photo_position
    align.crs_mod.photo_position = lambda p, cs: at[p.path]
    try:
        def pairs(**kw):
            return align._pairs(project, photos, [p.path for p in photos],
                                CalibrationOptions(template="oblique", **kw))
        few = pairs(neighbours_mode="custom", neighbours=8)
        auto = pairs()
    finally:
        align.crs_mod.photo_position = before
    assert len(few) < len(auto)


def test_matches_are_capped_on_a_copy(tmp_path):
    import sqlite3

    import numpy as np

    from photogrammetry.pipeline import sfm

    database = tmp_path / "database.db"
    db = sqlite3.connect(database)
    db.execute("create table two_view_geometries (pair_id integer, rows integer, data blob)")
    matches = np.array([[9, 9], [1, 2], [7, 0], [3, 3]], "<u4")
    db.execute("insert into two_view_geometries values (1, 4, ?)", (matches.tobytes(),))
    db.commit()
    db.close()

    assert sfm.cap_matches(database, tmp_path / "placing.db", 2) == (4, 2)
    for path, rows in ((tmp_path / "placing.db", [[1, 2], [3, 3]]), (database, matches.tolist())):
        db = sqlite3.connect(path)
        data, = db.execute("select data from two_view_geometries").fetchone()
        db.close()
        assert np.frombuffer(data, "<u4").reshape(-1, 2).tolist() == rows
