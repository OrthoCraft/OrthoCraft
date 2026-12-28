import io
import struct

import numpy as np
import pytest
from PIL import Image

from photogrammetry import native
from photogrammetry.pipeline import dense, fusion

W, H, F = 320, 240, 300.0
K = np.array([F, 0, (W - 1) / 2, 0, F, (H - 1) / 2, 0, 0, 1])
DOWN = np.array([1, 0, 0, 0, -1, 0, 0, 0, -1.0])  # looking straight down, north up
UP = 60.0
SLOPE = 0.1


def _ground(folder, number, x, y, luck, noise=0.0, block=None):
    """A photo of the plane z = SLOPE * x taken from (x, y, UP)."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    a, b = (u - K[2]) / F, (v - K[5]) / F
    depth = (UP - SLOPE * x) / (1 + SLOPE * a)  # z = UP - d, at x + a d
    depth = depth + luck.normal(0, noise, depth.shape) if noise else depth
    if block:
        block(depth)
    n = np.array([-SLOPE, 0, 1]) / np.hypot(SLOPE, 1)
    normal = np.broadcast_to(DOWN.reshape(3, 3) @ n, (H, W, 3))
    name = b"images/a.jpg"
    (folder / f"{number}.dmap").write_bytes(
        b"DR\x07\x00" + struct.pack("<4I2f", W, H, W, H, 1.0, 100.0)
        + struct.pack("<H", len(name)) + name + struct.pack("<2I", 1, number)
        + np.concatenate([K, DOWN, [x, y, UP]]).tobytes() + depth.astype("<f4").tobytes()
        + normal.astype("<f4").tobytes() + np.ones((H, W), "<f4").tobytes())
    Image.new("RGB", (W, H), (200, 100, 50)).save(folder / f"{number}.png")


def _join(folder, centres, **rules):
    m = len(centres)
    shared = np.full((m, m), 100.0)
    np.fill_diagonal(shared, 0)
    sink = io.BytesIO()
    count = fusion.join(folder, np.arange(m), centres, shared, np.full(m, 100), sink, dense._POINT,
                        3, lambda f: None, fusion.Rules(**rules))
    points = np.frombuffer(sink.getvalue(), dense._POINT)
    assert len(points) == count
    return points


needs_card = pytest.mark.skipif(not native.can_fuse(), reason="no GPU, or the code isn't built")
CENTRES = np.array([[x, y] for y in (0.0, 8.0) for x in (0.0, 10.0, 20.0)])


@needs_card
def test_the_surface_is_written_once_and_averaged(tmp_path):
    luck = np.random.default_rng(1)
    for i, (x, y) in enumerate(CENTRES):
        _ground(tmp_path, i, x, y, luck, noise=0.03)
    points = _join(tmp_path, CENTRES)
    x, y, z = points["xyz"].astype(float).T
    middle = (x > 0) & (x < 20) & (y > 0) & (y < 8)  # seen by all six
    off = (z - SLOPE * x)[middle]
    assert abs(off.mean()) < 0.002
    assert off.std() < 0.03 / np.sqrt(6) * 1.4
    pixel = (UP - SLOPE * 10) / F
    assert 0.9 < middle.sum() * pixel ** 2 / (20 * 8) < 1.2  # one point a pixel, not six
    assert np.allclose(points["rgb"], (200, 100, 50), atol=1)
    assert np.allclose(points["normal"], np.array([-SLOPE, 0, 1]) / np.hypot(SLOPE, 1), atol=0.01)


@needs_card
def test_what_one_photo_alone_claims_is_dropped(tmp_path):
    def floating(depth):
        depth[100:140, 140:180] = 40.0

    for i, (x, y) in enumerate(CENTRES):
        _ground(tmp_path, i, x, y, None, block=floating if i == 1 else None)
    z = _join(tmp_path, CENTRES)["xyz"][:, 2]
    assert z.max() < 10


def test_photos_are_taken_in_strips():
    centres = np.array([[x, y] for x in range(10) for y in range(5)], float) * 20
    found = fusion.order(np.arange(50), centres)
    assert sorted(found) == list(range(50))
    steps = np.linalg.norm(np.diff(centres[found], axis=0), axis=1)
    assert np.median(steps) <= 29


@needs_card
def test_a_patch_joins_like_the_whole(tmp_path):
    """Maps are cropped to where they have depths; the camera has to follow."""
    def patch(depth):
        keep = np.zeros(depth.shape, bool)
        keep[70:170, 90:230] = True
        depth[~keep] = 0

    for i, (x, y) in enumerate(CENTRES):
        _ground(tmp_path, i, x, y, None, block=patch)
    assert fusion.read(tmp_path / "0.dmap").depth.shape == (100, 140)
    assert fusion._pixels(tmp_path / "0.dmap") == 100 * 140
    x, y, z = _join(tmp_path, CENTRES)["xyz"].astype(float).T
    assert len(x) > 5000
    assert np.abs(z - SLOPE * x).max() < 0.002
    assert -14 < x.min() < x.max() < 34


def test_an_angled_photo_adds_only_what_straight_down_ones_missed():
    covered = fusion.Covered()
    ground = np.random.default_rng(0).uniform((0, 0, -0.005), (5, 5, 0.005), (20000, 3))
    covered.add(ground)
    above = np.array([[2.5, 2.5, 0.05], [2.5, 2.5, 0.2],  # the faint second layer
                      [2.5, 2.5, 1.5], [9.0, 9.0, 0.0]])  # up a wall, and off the side
    assert covered.has(above).tolist() == [True, True, False, False]
