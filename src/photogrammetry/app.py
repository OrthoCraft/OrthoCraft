"""Application entry point."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtWidgets import QApplication

from photogrammetry.core import fileicon
from photogrammetry.ui import theme
from photogrammetry.ui.main_window import MainWindow


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    # The old name stays underneath: Qt files the map cache under it.
    app.setApplicationName("Photogrammetry")
    if sys.platform == "win32":  # so the taskbar shows our icon, not Python's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("pixelChaser.app")
        try:
            if fileicon.register():
                fileicon.refresh_explorer()
        except OSError:
            pass  # only the icon on project files is lost
    theme.apply(app)
    window = MainWindow()
    window.showMaximized()
    if len(sys.argv) > 1:
        window.open_project(sys.argv[1])
    return app.exec()
