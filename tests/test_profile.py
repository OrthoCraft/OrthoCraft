import numpy as np

from photogrammetry.core import pointlod
from photogrammetry.ui import profile_view


class Cloud:
    def __init__(self, points):
        order, tiles = pointlod.build(points)
        self.data = type("Data", (), {"points": pointlod.take(points, order, tiles)})()
        self.tiles, self.cls = tiles, None


def test_cut_keeps_the_slice_along_the_line():
    x, y = np.meshgrid(np.arange(0, 20, 0.25), np.arange(0, 20, 0.25))
    points = np.column_stack([x.ravel(), y.ravel(), x.ravel() * 0.1]).astype(np.float32)
    cloud = Cloud(points)
    index, distance = profile_view.cut(cloud, (2, 5), (12, 5), 0.5, set())
    found = cloud.data.points[index]
    assert np.abs(found[:, 1] - 5).max() <= 0.25
    assert found[:, 0].min() == 2 and found[:, 0].max() == 12
    np.testing.assert_allclose(distance, found[:, 0] - 2, atol=1e-5)
    assert len(index) == 41 * 3
