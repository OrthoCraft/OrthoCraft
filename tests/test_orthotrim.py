import numpy as np
from osgeo import gdal

from photogrammetry.pipeline.ortho import STEP, _save_mosaic


def test_the_map_is_trimmed_to_the_outline(tmp_path):
    mosaic = np.full((20 * STEP, 20 * STEP, 3), 100, np.uint8)
    covered = np.ones((21, 21), bool)
    size = 20 * STEP
    outline = np.array([(0, size / 2), (size / 2, size / 2), (size / 2, size), (0, size)], float)
    _save_mosaic(tmp_path / "a.tif", mosaic, covered, np.array([0.0, size]), 1.0, "",
                 lambda f: None, inside=[outline])  # the top left quarter
    alpha = gdal.Open(str(tmp_path / "a.tif")).ReadAsArray()[3]
    assert alpha[:size // 2 - 1, :size // 2 - 1].all()
    assert not alpha[size // 2 + 2:].any() and not alpha[:, size // 2 + 2:].any()
