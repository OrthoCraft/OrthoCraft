import struct

import numpy as np

from photogrammetry.pipeline import depthmaps


def _map(path, views):
    name = b"images/a.jpg"
    path.write_bytes(b"DR\x0f\x00" + struct.pack("<4I2f", 8, 8, 8, 8, 1.0, 2.0)
                     + struct.pack("<H", len(name)) + name
                     + struct.pack(f"<I{len(views)}I", len(views), *views) + b"the depths" * 10000)


def test_a_depth_map_is_renumbered_for_another_scene(tmp_path):
    _map(tmp_path / "a.dmap", [4, 7, 9, 2])
    depthmaps.copy(tmp_path / "a.dmap", tmp_path / "b.dmap", {4: 0, 9: 1, 2: 2})
    data = (tmp_path / "b.dmap").read_bytes()
    assert depthmaps.views(data)[1] == [0, 1, 2]  # photo 7 isn't in that scene
    assert data.endswith(b"the depths" * 10000) and len(data) == (tmp_path / "a.dmap").stat().st_size - 4


def test_depth_groups_measure_each_photo_once():
    centres = np.column_stack([np.arange(250.0), np.zeros(250)])
    shared = (np.abs(np.subtract.outer(np.arange(250), np.arange(250))) < 4) * 100.0
    np.fill_diagonal(shared, 0)
    parts = depthmaps.groups(np.arange(250), centres, shared)
    assert sorted(np.concatenate([mine for mine, _ in parts])) == list(range(250))
    assert all(len(mine) <= depthmaps.GROUP and set(mine) <= set(scene) for mine, scene in parts)
    assert all(len(scene) <= len(mine) + 6 for mine, scene in parts)  # its near neighbours
