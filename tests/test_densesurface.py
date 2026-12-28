import numpy as np

from photogrammetry.pipeline import densesurface


def test_a_roof_point_is_not_taken_for_a_spike_and_a_spike_is():
    cell = 0.04
    grid = np.zeros((200, 200), np.float32)
    row, column = np.mgrid[:200, :200]
    roof = (column < 100) & (np.abs(row - 100) < 100 - column)  # a sharp corner 4 m long
    grid[roof] = 3.0
    grid[30:35, 160:165] = 3.0  # a stray
    have = np.ones(grid.shape, bool)
    densesurface._drop_spikes(grid, have, cell)
    assert have[roof].all()
    assert not have[30:35, 160:165].any()
