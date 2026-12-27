import numpy as np

from photogrammetry.pipeline import align

GSD = 0.006  # metres, about Kona's


def _misses(**bad):
    found = {str(n): np.array([0.008, -0.004, 0.006]) for n in range(201, 209)}
    found.update({k[1:]: np.array(v) for k, v in bad.items()})
    return found


def test_points_that_agree_are_not_doubted():
    assert align.judge(_misses(), GSD) == []


def test_the_odd_point_is_named_worst_first():
    found = _misses(p213=(0.01, 0.0, 0.15), p207=(0.08, 0.0, 0.0))
    assert align.judge(found, GSD) == ["213", "207"]


def test_limits_never_fall_below_a_few_pixels():
    across, height = align.limits_for({"a": np.zeros(3), "b": np.zeros(3)}, GSD)
    assert across == 5 * GSD and height == 9 * GSD
