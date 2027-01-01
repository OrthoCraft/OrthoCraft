import numpy as np

from photogrammetry.core import classedit, classes, contours


def _slope(n=11):
    """A plane rising 1 in 10 to the east, as a TIN."""
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    points = np.column_stack([x.ravel(), y.ravel(), 10 + x.ravel() / 4])
    at = np.arange(n * n).reshape(n, n)
    a, b, c, d = (at[:-1, :-1].ravel(), at[:-1, 1:].ravel(),
                  at[1:, :-1].ravel(), at[1:, 1:].ravel())
    return points, np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])


def test_lines_run_where_the_surface_has_that_height():
    lines = contours.of_tin(*_slope(), 1.0)
    assert [h for h, _ in sorted(lines, key=lambda x: x[0])] == [11.0, 12.0]
    for height, xy in lines:
        assert np.allclose(xy[:, 0], (height - 10) * 4)
        assert xy[:, 1].min() == 0 and xy[:, 1].max() == 10


def test_short_lines_are_left_out_and_left_out_lines_are_remembered(tmp_path):
    points, faces = _slope(3)
    assert contours.of_tin(points, faces, 0.25, least=50) == []
    lines = contours.of_tin(*_slope(), 1.0)
    contours.save(tmp_path / "c.npz", lines, {1}, "made")
    back, out, made = contours.load(tmp_path / "c.npz")
    assert out == {1} and made == "made" and len(back) == len(lines)
    assert contours.left_out_again(back, out, lines[::-1], 1.0) == {0}


def test_contours_run_straight_between_the_lines_of_a_wall():
    from photogrammetry.core import breaklines

    rng = np.random.default_rng(0)
    x, y = np.meshgrid(np.arange(-20, 21, 2.0), np.arange(0, 41, 2.0))
    ground = np.column_stack([x.ravel(), y.ravel(), np.where(x.ravel() > 0, 5.0, 0.0)])
    smear = np.abs(ground[:, 0]) <= 2  # the cloud's blurred idea of the wall's face
    ground[smear, 2] = rng.uniform(0, 5, smear.sum())
    top = np.column_stack([np.zeros(9), np.arange(0, 41, 5.0), np.full(9, 5.0)])
    wander = np.array([-.4, -.3, .1, -.5, .2, -.3, -.4, .1, -.3])  # crosses the top line
    bottom = np.column_stack([wander, np.arange(0, 41, 5.0), np.zeros(9)])
    lines = breaklines.held_apart([("B", top), ("B", bottom)],
                                  lambda xy: np.where(xy[:, 0] > 0, 5.0, 0.0), 1.0)
    assert (lines[1][1][:, 0] <= -0.2).all()  # now kept on the low side
    points, faces, missed = breaklines.triangulate(
        ground, lines, 2.0, lambda xy: np.ones(len(xy), bool))
    assert not missed
    made = contours.of_tin(points, faces, 1.0)
    across = [xy for h, xy in made if 0.5 < h < 4.5]
    assert len(across) == 4
    for xy in across:
        inner = xy[(xy[:, 1] > 3) & (xy[:, 1] < 37)]
        assert (np.abs(inner[:, 0]) <= 0.55).all() and np.ptp(xy[:, 1]) > 38


def test_a_narrow_ditch_keeps_its_depth():
    x, y = np.meshgrid(np.arange(0, 20, 0.1), np.arange(0, 20, 0.1))
    z = 10 - np.clip(1 - np.abs(x - 10) / 0.8, 0, None)  # 1 m deep, 1.6 m across
    xyz = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(np.float32)
    ground = classedit.Ground(xyz, np.full(len(xyz), classes.GROUND, np.uint8), "m")
    grid = ground.grid()
    assert np.nanmin(grid) < 9.4  # a wide average alone gives about 9.6
    assert abs(np.nanmax(grid) - 10) < 0.01


def test_only_a_wall_is_crossed_where_no_ground_was_seen():
    from photogrammetry.core import breaklines

    top = np.array([(0, 0, 5.0), (0, 40, 5.0)])
    bottom = np.array([(-1, 0, 0.0), (-1, 40, 0.0)])
    at = np.array([(-0.6, 20), (2, 20), (-3, 20), (0.2, 20)], float)
    assert breaklines.between(at, [top, bottom]).tolist() == [True, False, False, True]
    assert breaklines.between(at, [top]).tolist() == [False, False, False, True]


def test_smoothing_takes_out_jags_without_moving_far_or_crossing():
    x = np.arange(0, 41.0)
    jagged = np.column_stack([x, np.where(x % 2, 0.4, -0.4)])
    beside = jagged + [0, 1.0]
    lines = [(1.0, jagged), (2.0, beside)]
    at = np.linspace(5, 35, 61)
    for level, most in (("Light", 0.2), ("Strong", 1.5)):
        (_, low), (_, high) = contours.smoothed(lines, level)
        one, two = (np.interp(at, xy[:, 0], xy[:, 1]) for xy in (low, high))
        assert np.abs(one).max() < 0.25  # the zigzag is gone
        assert np.allclose(low[[0, -1]], jagged[[0, -1]])  # ends stay
        assert (two - one).min() > 0.5 and np.abs(low[:, 1]).max() <= 0.4 + most
    assert contours.smoothed(lines, "Off") is lines


def test_lines_carry_across_ground_taken_out_by_hand():
    x, y = np.meshgrid(np.arange(0, 40, 0.2), np.arange(0, 40, 0.2))
    xyz = np.column_stack([x.ravel(), y.ravel(), x.ravel() / 4]).astype(np.float32)
    cls = np.full(len(xyz), classes.GROUND, np.uint8)
    hole = (np.abs(xyz[:, 0] - 18) < 6) & (np.abs(xyz[:, 1] - 20) < 6)
    cls[hole] = classes.UNCLASSIFIED
    ground = classedit.Ground(xyz, cls, "m")

    def crossed(lines):  # the 4.5 line runs north at x = 18, through the hole
        return any(np.ptp(xy[:, 1]) > 38 for h, xy in lines if h == 4.5)

    assert not crossed(ground.lines(np.zeros(3), 0.5, 1.0))
    assert crossed(ground.lines(np.zeros(3), 0.5, 1.0, excluded=xyz[hole]))


def test_an_area_is_interpolated_from_the_ground_around_it():
    x, y = np.meshgrid(np.arange(0, 40, 0.2), np.arange(0, 40, 0.2))
    z = x / 4 + np.where((np.abs(x - 18) < 4) & (np.abs(y - 20) < 4), 3.0, 0.0)  # a mound
    xyz = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(np.float32)
    ground = classedit.Ground(xyz, np.full(len(xyz), classes.GROUND, np.uint8), "m")
    area = np.stack(np.meshgrid(np.arange(11, 25, 0.3), np.arange(13, 27, 0.3)), -1).reshape(-1, 2)

    def top(areas):
        made = ground.lines(np.zeros(3), 0.5, 1.0, areas=areas)
        return max(h for h, xy in made if ((np.abs(xy - (18, 20)) < 3).all(axis=1)).any())

    assert top([]) >= 7 and top([area]) <= 5.5
    assert ground.filled is None and ground.count.sum() == len(xyz)  # left as it was
