import numpy as np

from photogrammetry.core import area
from photogrammetry.core.project import Feature, Layer, Project
from photogrammetry.pipeline import dense


def test_the_drawn_outline_limits_the_dense_cloud(tmp_path):
    project = Project()
    assert area.Area.of(project, np.zeros(3)) is None
    project.layers.append(Layer(area.LAYER, "#ffffff"))
    project.features.append(Feature(area.LAYER, "polygon", [
        [1000.0, 2000.0, None], [1100.0, 2000.0, None], [1100.0, 2050.0, 5.0]]))
    origin = np.array([1000.0, 2000.0, 0.0])
    inside = area.Area.of(project, origin)
    metres = 1200 / 3937 if project.crs.unit == "us-ft" else {"ft": 0.3048, "m": 1.0}[project.crs.unit]
    spots = np.array([[80, 10], [-5, 0], [10, 45], [500, 500], [-500, 0]]) * metres
    assert list(inside.contains(spots)) == [True, True, False, False, False]

    points = np.zeros(len(spots), dense._POINT)
    points["xyz"][:, :2] = spots
    ply = tmp_path / "fused.ply"
    ply.write_bytes(b"ply\nelement vertex 5\nend_header\n" + points.tobytes())
    assert dense._to_las(ply, tmp_path / "dense.las", origin, metres, 0.0, inside) == 2
    # The saved points stop at the line itself, not at the margin around it.
    cut = area.Area.of(project, origin, margin=0.0, cell=area.FINE_CELL)
    assert dense._to_las(ply, tmp_path / "cut.las", origin, metres, 0.0, cut) == 1


def test_a_fine_outline_hands_over_evenly_across_its_edge():
    from photogrammetry.core.area import Area

    fine = Area([np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])], margin=0.0)
    share = fine.share(np.array([[5.0, 5], [10.25, 5], [12, 5], [500, 5]]), width=0.5)
    assert share[0] == 1 and 0.3 < share[1] < 0.8 and share[2] == 0 and share[3] == 0


def test_fine_points_are_swapped_into_a_finished_cloud(tmp_path):
    import laspy

    from photogrammetry.core.area import Area
    from photogrammetry.pipeline import dense

    def ply(path, step, height):
        x, y = np.meshgrid(np.arange(0, 10, step), np.arange(0, 10, step))
        points = np.zeros(x.size, dense._POINT)
        points["xyz"] = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, height)])
        head = "ply\nformat binary_little_endian 1.0\nelement vertex {}\nend_header\n"
        path.write_bytes(head.format(len(points)).encode() + points.tobytes())

    origin = np.array([1000.0, 2000.0, 50.0])
    ply(tmp_path / "coarse.ply", 0.2, 0.0)
    ply(tmp_path / "fine.ply", 0.1, 1.0)
    cloud = tmp_path / "dense.las"
    dense._to_las(tmp_path / "coarse.ply", cloud, origin, 1.0)
    ramp = Area([np.array([[2.0, 2], [6, 2], [6, 6], [2, 6]])], margin=0.0)
    for _ in range(2):  # doing it again doesn't pile points up
        dense._add_patch(cloud, tmp_path / "fine.ply", ramp, 0.5, origin, 1.0, 0.0, "off",
                         lambda f, m: None)
        las = laspy.read(cloud)
        x, y, z = np.asarray(las.x) - 1000, np.asarray(las.y) - 2000, np.asarray(las.z) - 50
        inside = (x > 2.5) & (x < 5.5) & (y > 2.5) & (y < 5.5)
        outside = (x > 7.5) | (y > 7.5)
        assert np.allclose(z[inside], 1) and 800 < inside.sum() < 900
        assert np.allclose(z[outside], 0) and outside.sum() == (50 * 50 - 38 * 38)
