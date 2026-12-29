"""A made-up roof with a sawtoothed eave, and a tree beside it."""
import numpy as np

from photogrammetry.pipeline import roofedges

CELL = 0.05


def site():
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:600, 0:900] * CELL
    grid = 0.02 * x
    tooth = 0.25 * np.abs((x % 1.0) - 0.5) - 0.06  # the north eave, in and out
    roof = (x > 8) & (x < 20) & (y > 8) & (y < 18 + tooth)
    grid = np.where(roof, 4.0 + 0.1 * (y - 8), grid)
    tree = np.hypot(x - 32, y - 13) < 4
    grid = np.where(tree, 5 + rng.normal(0, 0.4, x.shape), grid)
    return grid.astype(np.float32), tree


def eave(grid):
    """The northern end of the roof in each column."""
    high = grid[200:420, 200:360] > 2.5
    return np.array([np.flatnonzero(column).max() for column in high.T]) * CELL


def test_the_eave_is_straightened_and_the_tree_left_alone():
    grid, tree = site()
    new, changed, drawn = roofedges.straighten(grid, CELL)
    assert np.std(eave(grid)) > 0.03
    assert np.std(eave(new)) < 0.4 * np.std(eave(grid))
    assert not changed[tree].any()
    # photos also go over the gutter; the measured surface does not move out to it
    assert 0.04 < eave(drawn).mean() - eave(new).mean() < 0.25
    assert abs(eave(new).mean() - eave(grid).mean()) < 0.1
