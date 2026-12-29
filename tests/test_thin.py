import laspy
import numpy as np

from photogrammetry.core import thin


def test_thinning_keeps_the_kerb_and_thins_the_road(tmp_path):
    y, x = (np.mgrid[0:600, 0:600] + 0.5) * 0.01  # a 6 m square, a point each cm
    z = np.where(x > 3.0, 0.15, 0.0)  # with a kerb down the middle
    x, y, z = x.ravel(), y.ravel(), z.ravel()
    face = np.mgrid[0:600, 1:15].reshape(2, -1) * 0.01  # the kerb's face
    x, y, z = np.r_[x, np.full(face.shape[1], 3.0)], np.r_[y, face[0]], np.r_[z, face[1]]
    las = laspy.LasData(laspy.LasHeader(point_format=2, version="1.2"))
    las.header.scales = [0.001] * 3
    las.x, las.y, las.z = x, y, z
    las.red = las.green = las.blue = np.full(len(x), 30000, np.uint16)
    las.write(str(tmp_path / "cloud.las"))

    record = {}
    before, after = thin.thin_las(tmp_path / "cloud.las", 1.0, 0.01,
                                  marks=[("A", 1.0, 1.0)], record=record)
    assert record["before"] == before and record["after"] == after
    assert record["lost_squares"] == 0 and record["changed_squares"] == 0
    name, old, new, was, now = record["marks"][0]
    assert 0 < new == old and was == now == 0.0  # nothing is thinned at a surveyed point
    kept = laspy.read(tmp_path / "cloud.las")
    assert before == len(x) and after == len(kept.x) and after < 0.4 * before
    # Every point by the kerb is still there, and none has moved.
    near = lambda a: int((np.abs(np.asarray(a) - 3.0) < 0.2).sum())
    assert near(kept.x) == near(x)
    assert set(np.round(np.asarray(kept.z), 3)) <= set(np.round(z, 3))
    # Flat ground is thinner but has no holes: a point in every 5 cm square.
    flat = np.asarray(kept.x) < 2.5
    cells = set(zip((np.asarray(kept.x)[flat] / 0.05).astype(int),
                    (np.asarray(kept.y)[flat] / 0.05).astype(int)))
    assert len(cells) == 50 * 120
