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


def test_esc_and_ctrl_z_in_edit_mosaic():
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    from photogrammetry.ui.map_view import MapView
    from photogrammetry.ui.state import AppState

    app = QApplication.instance() or QApplication([])
    view = MapView(AppState())
    left = []
    view.dismissed.connect(lambda: left.append(1))
    view.set_outlining(True)
    view._outline = [(0, 0), (1, 0), (1, 1)]
    view._close_outline()

    def press(key, mods=Qt.KeyboardModifier.NoModifier):
        app.sendEvent(view, QKeyEvent(QEvent.Type.KeyPress, key, mods))

    undo = (Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    press(*undo)
    assert view.closed_outline() is None and len(view._outline) == 3  # open again
    press(*undo)
    assert len(view._outline) == 2
    press(Qt.Key.Key_Escape)
    assert view._outline == [] and not left
    press(Qt.Key.Key_Escape)
    assert left == [1]
