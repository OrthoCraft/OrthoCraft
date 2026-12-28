"""The loaded cloud's heights, on a made-up curb: 40 ft straight, a turn, 20 ft more."""

import numpy as np
import pytest

from photogrammetry.core import featureline
from photogrammetry.core.heights import CloudHeights, LoadedHeights
from photogrammetry.core.pointlod import Tiles

ORIGIN = np.array([1_480_000.0, 282_000.0, 300.0])
WIDTH, HEIGHT, RADIUS = 0.8, 0.5, 15.0


def path_distance(x, y):
    """Signed distance from the curb's middle line, positive to its left."""
    straight = np.where((x >= 0) & (x <= 40), y, np.inf)
    cx, cy = 40.0, RADIUS
    turning = (x > cx) & (y <= cy)
    bend = np.where(turning, RADIUS - np.hypot(x - cx, y - cy), np.inf)
    after = np.where((y > cy) & (y <= cy + 20) & (x > cx), (cx + RADIUS) - x, np.inf)
    out = np.stack([straight, bend, after])
    return out[np.abs(out).argmin(0), np.arange(len(x))]


@pytest.fixture(scope="module")
def cloud():
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-5, 65, 600_000), rng.uniform(-10, 40, 600_000)
    d = path_distance(x, y)
    z = np.where(np.abs(d) <= WIDTH / 2, HEIGHT, 0.0) + rng.normal(0, 0.01, len(x))
    xyz = np.column_stack([x, y, z]).astype(np.float32)
    tiles = Tiles(np.array([0, len(xyz)]), np.array([xyz.min(0)]), np.array([xyz.max(0)]))
    return featureline.Cloud(xyz, tiles, ORIGIN, "us-ft")


def at(x, y):
    return ORIGIN[0] + x, ORIGIN[1] + y


def test_heights_from_the_loaded_cloud_match_the_grid(cloud, tmp_path):
    import laspy

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales, header.offsets = [0.001] * 3, ORIGIN
    las = laspy.LasData(header)
    world = cloud.xyz.astype(float) + ORIGIN
    las.x, las.y, las.z = world[:, 0], world[:, 1], world[:, 2]
    path = tmp_path / "cloud.las"
    las.write(path)
    grid = CloudHeights(path, "us-ft")
    loaded = LoadedHeights(cloud, path, "us-ft")
    rng = np.random.default_rng(5)
    apart = []
    for x, y in zip(rng.uniform(0, 55, 200), rng.uniform(-2, 30, 200)):
        a, b = grid.sample(*at(x, y)), loaded.sample(*at(x, y))
        assert (a is None) == (b is None)
        if a is not None:
            apart.append(abs(a - b))
    # The file rounds to a thousandth, which moves the odd point into the next cell.
    assert np.percentile(apart, 95) < 0.005 and max(apart) < 0.1
