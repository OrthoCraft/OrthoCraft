import numpy as np

from photogrammetry.core.photos import unfixed
from photogrammetry.core.project import Photo
from photogrammetry.pipeline import align


def test_tie_points_cover_the_corners_of_a_photo(monkeypatch):
    monkeypatch.setattr(align, "MAX_POINTS", 100)
    C = np.array([[0.0, 0, 100], [30, 0, 100]])
    rng = np.random.default_rng(1)
    X = np.zeros((1000, 3))
    X[:, :2] = rng.uniform(0, 30, (1000, 2))
    at = np.full((1000, 2), 0.5) + rng.uniform(-0.05, 0.05, (1000, 2))
    at[:5] = 0.98  # a few points in one corner
    cam = np.tile([0, 1], 1000)
    point = np.repeat(np.arange(1000), 2)
    keep = align._thin(cam, point, np.repeat(at, 2, axis=0), X, C)
    assert len(keep) <= 100 and set(range(5)) <= set(keep)


def test_only_a_recorded_missing_fix_counts():
    photos = [Photo("a", rtk_flag=50), Photo("b", rtk_flag=16), Photo("c")]
    assert [p.path for p in unfixed(photos)] == ["b"]
