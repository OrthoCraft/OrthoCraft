"""The 3D view of the sparse cloud with the cameras and control points."""

from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pyvistaqt import QtInteractor

from .camera_controls import Controls
from .point_markers import PointMarkers

BACKGROUND = "#17201a"
MAX_SHOWN = 4_000_000


class SparseView(QWidget):
    point_clicked = Signal(str)

    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        self.plotter.set_background(BACKGROUND)
        self.controls = Controls(self.plotter, points=self._grabbable, clicked=self._click)
        box.addWidget(self.plotter.interactor)
        self.markers = PointMarkers(self.plotter, every_line=True)
        self.shown = self.markers.shown
        self.shown["points"] = True
        self.point_size = 3
        self._cloud = self._xyz = self._note = None

    # Scene ----------------------------------------------------------------

    def set_cloud(self, xyz: np.ndarray | None, rgb: np.ndarray | None) -> None:
        if self._cloud is not None:
            self.plotter.remove_actor(self._cloud, render=False)
            self._cloud = None
        self._xyz = None
        if xyz is not None and len(xyz):
            step = max(1, -(-len(xyz) // MAX_SHOWN))
            self._xyz = np.asarray(xyz[::step], np.float32)
            data = pv.PolyData(self._xyz)
            data["RGB"] = rgb[::step]
            self._cloud = self.plotter.add_mesh(
                data, scalars="RGB", rgb=True, style="points", point_size=self.point_size,
                lighting=False, reset_camera=False, pickable=False, render=False)
        self._apply()

    def set_cameras(self, poses: list) -> None:
        self.markers.set_cameras(poses)
        self._apply()

    def set_exaggerate(self, on: bool) -> None:
        self.markers.exaggerate = on
        self.markers.apply()

    def set_points(self, points: list, unit: str = "") -> None:
        self.markers.set_points(points, unit)
        self._apply()

    def select(self, name: str | None) -> None:
        self.markers.select(name)

    def set_shown(self, key: str, on: bool) -> None:
        self.shown[key] = on
        self._apply()

    def set_size(self, size: int) -> None:
        self.point_size = size
        if self._cloud is not None:
            self._cloud.prop.point_size = size
        self.plotter.render()

    def set_note(self, text: str) -> None:
        if self._note is not None:
            self.plotter.remove_actor(self._note, render=False)
            self._note = None
        if text:
            self._note = self.plotter.add_text(text, position="upper_left", font_size=10,
                                               color="#c9d8cd", render=False)
        self.plotter.render()

    def _apply(self) -> None:
        if self._cloud is not None:
            self._cloud.SetVisibility(self.shown["points"])
        self.markers.apply()

    # Viewing --------------------------------------------------------------

    def fit(self) -> None:
        self.controls.view("fit")

    def top(self) -> None:
        self.controls.view("top")

    def _grabbable(self):
        return self._xyz if self.shown["points"] else None

    def _click(self, pos, button) -> None:
        if button == Qt.MouseButton.LeftButton:
            name = self.markers.at(pos)
            if name:
                self.point_clicked.emit(name)

    def shutdown(self) -> None:
        self.plotter.close()
