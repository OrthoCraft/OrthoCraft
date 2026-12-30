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
