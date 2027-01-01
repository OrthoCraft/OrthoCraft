"""Application entry point."""

from __future__ import annotations

import ctypes
import importlib
import sys

from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QSplashScreen

LOGO = Path(__file__).resolve().parent / "resources" / "logo.png"


class Splash(QSplashScreen):
    """The logo, with a thin yellow bar inside its lower edge that fills as the app loads."""

    def __init__(self):
        self.logo = QPixmap(str(LOGO)).scaled(
            320, 320, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        super().__init__(self.logo)
        self.progress(0.0)

    def progress(self, done: float) -> None:
        image = QPixmap(self.logo)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        bar = QRectF(image.width() * 0.22, image.height() - 26, image.width() * 0.56, 5)
        for colour, share in ((QColor(255, 255, 255, 60), 1.0), (QColor("#ffcc26"), done)):
            if share > 0:
                painter.setBrush(colour)
                painter.drawRoundedRect(QRectF(bar.x(), bar.y(), bar.width() * share, bar.height()), 2.5, 2.5)
        painter.end()
        self.setPixmap(image)
        self.repaint()
        QApplication.processEvents()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    # The old name stays underneath: Qt files the map cache under it.
    app.setApplicationName("Photogrammetry")
    # Up first: loading the rest takes a few seconds.
    splash = Splash()
    splash.show()
    app.processEvents()
    # The slowest libraries one at a time, so the bar can move between them.
    for module, done in (("numpy", 0.1), ("scipy.ndimage", 0.3), ("photogrammetry.pipeline", 0.6),
                         ("photogrammetry.ui.actions", 0.75)):
        importlib.import_module(module)
        splash.progress(done)
    from photogrammetry.core import fileicon
    from photogrammetry.ui import theme
    from photogrammetry.ui.main_window import MainWindow
    if sys.platform == "win32":  # so the taskbar shows our icon, not Python's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("OrthoCraft.app")
        try:
            if fileicon.register():
                fileicon.refresh_explorer()
        except OSError:
            pass  # only the icon on project files is lost
    theme.apply(app)
    splash.progress(0.85)
    window = MainWindow()
    splash.progress(1.0)
    window.showMaximized()
    splash.finish(window)
    if len(sys.argv) > 1:
        window.open_project(sys.argv[1])
    return app.exec()
