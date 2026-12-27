"""Trace Edge on a made-up curb: 40 ft straight, a quarter turn of 15 ft radius, 20 ft more."""

import numpy as np
import pytest

from photogrammetry.core import featureline, linework
from photogrammetry.core.heights import CloudHeights, LoadedHeights
from photogrammetry.core.pointlod import Tiles
from photogrammetry.core.project import Feature, KIND_LINE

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


WALK = [at(x, 0) for x in range(6, 41, 3)] + [
    at(40 + RADIUS * np.sin(a), RADIUS * (1 - np.cos(a))) for a in np.linspace(0, np.pi / 2, 9)
] + [at(55, y) for y in range(17, 33, 3)]

# Bottom, top face, top back, back bottom: what each click is, and where it should run.
FOUR = [(-WIDTH / 2 - 0.05, 0.0), (-WIDTH / 2 + 0.05, HEIGHT),
        (WIDTH / 2 - 0.05, HEIGHT), (WIDTH / 2 + 0.05, 0.0)]


def walk(tracer, places=WALK):
    for p in places:
        tracer.move(*p)


def off_the_edge(line, offset):
    vertices, segments = line
    drawn = linework.tessellate(Feature("x", KIND_LINE, vertices, segments), 0.01)[0]
    local = drawn - ORIGIN
    return np.abs(path_distance(local[:, 0], local[:, 1]) - offset), local[:, 2], drawn


def test_four_lines_follow_the_cursor_round_the_bend(cloud):
    tracer = featureline.Tracer(cloud, multi=True)
    for y, z in FOUR:
        assert tracer.click(*at(2, y), ORIGIN[2] + z)
    assert not tracer.move(*at(20, 0))  # the starts aren't closed yet
    assert tracer.enter() is None
    walk(tracer)
    lines = tracer.enter()
    assert len(lines) == 4 and not tracer.active
    for (y, z), line in zip(FOUR, lines):
        off, heights, drawn = off_the_edge(line, np.sign(y) * WIDTH / 2)
        assert np.percentile(off, 95) < 0.2
        assert np.median(heights) == pytest.approx(z, abs=0.05)
        assert linework.length(Feature("x", KIND_LINE, *line), 0.01) > 75
        assert len(line[0]) <= 9 and any(m is not None for m in line[1])


def test_one_line_vertices_and_undo(cloud):
    tracer = featureline.Tracer(cloud)
    tracer.click(*at(2, WIDTH / 2), ORIGIN[2] + HEIGHT)
    walk(tracer, WALK[:5])
    tracer.click(*WALK[4])
    walk(tracer, WALK[5:12])
    tracer.click(*WALK[11])
    assert len(tracer.done) == 2
    tracer.undo()
    assert len(tracer.done) == 1
    end = tracer.preview()[0][0][0][-1]
    assert np.hypot(end[0] - WALK[4][0], end[1] - WALK[4][1]) < 1.0
    walk(tracer, WALK[5:])
    (line,) = tracer.enter()
    assert linework.length(Feature("x", KIND_LINE, *line), 0.01) > 75
    tracer.click(*at(2, WIDTH / 2), ORIGIN[2] + HEIGHT)
    tracer.undo()
    assert not tracer.active


def test_straight_to_the_cursor_where_there_is_no_edge(cloud):
    tracer = featureline.Tracer(cloud)
    tracer.click(*at(2, 25))
    assert tracer.move(*at(12, 25))
    tracer.click(*at(12, 25))
    tracer.move(*at(12, 33))
    (vertices, segments), = tracer.enter()
    assert np.allclose(np.array(vertices)[:, :2] - ORIGIN[:2], [[2, 25], [12, 25], [12, 33]], atol=0.05)
    assert segments == []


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
