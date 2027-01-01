"""Photo Match: a surface that fits the photos scores near 0, a raised one far from it."""

import numpy as np
from PIL import Image
from scipy import ndimage

from photogrammetry.pipeline import photomatch

DOWN = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])  # a camera looking straight down
LENS = np.array([500.0, 500.0, 200.0, 200.0, 0, 0, 0, 0, 0])


def flight(folder):
    """Four photos of flat, speckled ground, from 20 m up."""
    speckle = ndimage.gaussian_filter(np.random.default_rng(0).uniform(0, 255, (800, 800)), 3)
    speckle = (speckle - speckle.mean()) * 5 + 128  # 5 cm to a pixel of it, 40 m across
    cameras = []
    for k, (x, y) in enumerate(((-5, 0), (5, 0), (0, -5), (0, 5))):
        v, u = np.mgrid[0:400, 0:400] + 0.5
        east = x + (u - 200) / 500 * 20
        north = y - (v - 200) / 500 * 20
        seen = ndimage.map_coordinates(speckle, [(north + 20) * 20, (east + 20) * 20], order=1)
        path = folder / f"{k}.png"
        Image.fromarray(np.clip(seen, 0, 255).astype(np.uint8)).save(path)
        cameras.append((str(path), path.name, DOWN, np.array([x, y, 20.0]), LENS))
    return cameras


def test_a_raised_patch_of_ground_stops_matching(tmp_path):
    cameras = flight(tmp_path)
    x, y = np.meshgrid(np.arange(-3, 3, 0.02), np.arange(-3, 3, 0.02))
    ground = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]).astype(np.float32)
    raised = ground.copy()
    middle = np.hypot(raised[:, 0], raised[:, 1]) < 1.5
    raised[middle, 2] = 0.5
    medians = []
    for points in (ground, raised):
        score = photomatch.score(points, cameras)
        judged = score[middle][score[middle] > 0]
        assert len(judged) > 0.8 * middle.sum()
        medians.append((np.median(judged) - 1) / 254)
    assert medians[0] < 0.1 and medians[1] > 0.4
