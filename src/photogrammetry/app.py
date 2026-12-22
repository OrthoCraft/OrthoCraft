"""Application entry point."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtWidgets import QApplication

from photogrammetry import APP_NAME
from photogrammetry.ui import theme
from photogrammetry.ui.main_window import MainWindow


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    if sys.platform == "win32":  # so the taskbar shows our icon, not Python's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("photogrammetry.app")
    theme.apply(app)
    window = MainWindow()
    window.showMaximized()
    if len(sys.argv) > 1:
        window.open_project(sys.argv[1])
    return app.exec()
