"""Point cloud and mesh view with linework drawing on the surface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor

from photogrammetry.core import model3d
from photogrammetry.core.project import KIND_POINT, KIND_POLYGON

from . import theme
from .state import TOOL_SELECT, AppState
from .widgets import Card, ChipRow, button, muted
from .workers import run_task

SOURCES = (("Point cloud", "point_cloud"), ("Mesh", "mesh"))
CLICK_SLOP = 4


class View3D(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.model: model3d.Model | None = None
        self._loaded = ""
        self._press: QPointF | None = None
        self._actor = None
        self._overlays: list = []

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        card = Card()
        box.addWidget(card)
        bar = QHBoxLayout()
        self.source = ChipRow(SOURCES)
        self.source.currentIndexChanged.connect(lambda _: self.reload())
        bar.addWidget(self.source)
        bar.addStretch(1)
        self.info = muted()
        self.info.setWordWrap(False)
        bar.addWidget(self.info)
        bar.addWidget(QLabel("Point size"))
        self.size = QSpinBox(minimum=1, maximum=10, value=3)
        self.size.valueChanged.connect(self._resize_points)
        bar.addWidget(self.size)
        bar.addWidget(button("Open file…", self._open))
        bar.addWidget(button("Top view", self._top))
        bar.addWidget(button("Fit", self._fit))
        card.body.addLayout(bar)

        self.plotter = QtInteractor(self)
        self.plotter.set_background(theme.VIEWPORT)
        self.plotter.interactor.installEventFilter(self)
        card.body.addWidget(self.plotter.interactor, 1)

        state.features_changed.connect(self._draw_linework)
        state.products_changed.connect(self._stale)
        state.project_replaced.connect(self._stale)

    # Model ---------------------------------------------------------------

    def _path(self) -> str:
        return getattr(self.state.project.products, self.source.currentData())

    def _stale(self):
        if self.isVisible():
            self.reload()
        else:
            self._loaded = None

    def showEvent(self, event):
        super().showEvent(event)
        if self._loaded != self._path():
            self.reload()

    def reload(self) -> None:
        path = self._path()
        self._loaded = path
        self.plotter.clear()
        self.model, self._actor, self._overlays = None, None, []
        if not path or not Path(path).exists():
            what = self.source.currentText().lower()
            self.info.setText("")
            self.plotter.add_text(f"No {what} yet. Process the photos or open a file.",
                                  position="upper_left", font_size=10, color=theme.MUTED)
            self.plotter.render()
            return
        model = run_task(self, f"Loading {Path(path).name}", lambda _p: model3d.load(path))
        if model is None:
            return
        self.model = model
        kwargs = {"rgb": True, "scalars": model.rgb} if model.rgb else {"color": "#b8b8b8"}
        if not model.is_mesh:
            kwargs |= {"style": "points", "point_size": self.size.value(), "lighting": False}
        else:
            kwargs |= {"lighting": not model.rgb}
        self._actor = self.plotter.add_mesh(model.data, reset_camera=False, **kwargs)
        kind = "vertices" if model.is_mesh else "points"
        shown = model.data.n_points
        self.info.setText(f"{model.total_points:,} {kind}" if shown == model.total_points
                          else f"Showing {shown:,} of {model.total_points:,} {kind}")
        self._draw_linework()
        self._fit()

    def _open(self):
        key = self.source.currentData()
        suffixes = model3d.MESH_SUFFIXES if key == "mesh" else model3d.CLOUD_SUFFIXES
        path, _ = QFileDialog.getOpenFileName(
            self, "Open " + self.source.currentText().lower(), "",
            "3D data (" + " ".join("*" + s for s in suffixes) + ")")
        if path:
            setattr(self.state.project.products, key, path)
            self.state.touch(self.state.products_changed)

    def _fit(self):
        self.plotter.view_isometric()
        self.plotter.reset_camera()

    def _top(self):
        self.plotter.view_xy()
        self.plotter.reset_camera()

    def _resize_points(self, value):
        if self._actor is not None and not self.model.is_mesh:
            self._actor.prop.point_size = value
            self.plotter.render()

    # Linework ------------------------------------------------------------

    def _local(self, vertices) -> np.ndarray:
        """World vertices relative to the model, filling missing heights."""
        ground = self.model.origin[2] + self.model.data.center[2]
        out = []
        for e, n, z in vertices:
            if z is None:
                z = self.state.elevation(e, n)
            out.append((e, n, ground if z is None else z))
        return (np.array(out, float) - self.model.origin).astype(np.float32)

    def _draw_linework(self):
        if self.model is None:
            return
        for actor in self._overlays:
            self.plotter.remove_actor(actor, render=False)
        self._overlays = []
        project = self.state.project
        items = []
        for i, f in enumerate(project.features):
            layer = project.layer(f.layer)
            if layer and layer.visible:
                selected = i == self.state.selected
                items.append((f.kind, f.vertices, "#ffffff" if selected else layer.color,
                              6 if selected else 3))
        if self.state.draft:
            layer = project.layer(self.state.active_layer)
            items.append(("draft", self.state.draft, layer.color if layer else "#ffffff", 3))
        for kind, vertices, color, width in items:
            pts = self._local(vertices)
            options = {"color": color, "lighting": False, "reset_camera": False,
                       "pickable": False, "render": False}
            if kind == KIND_POINT or len(pts) == 1:
                actor = self.plotter.add_mesh(pv.PolyData(pts), point_size=width * 4,
                                              render_points_as_spheres=True, **options)
            else:
                line = pv.lines_from_points(pts, close=kind == KIND_POLYGON)
                actor = self.plotter.add_mesh(line, line_width=width,
                                              render_lines_as_tubes=True, **options)
            self._overlays.append(actor)
        self.plotter.render()

    # Picking -------------------------------------------------------------

    def _surface_point(self, pos: QPointF) -> np.ndarray | None:
        """World position under the cursor, read from the depth buffer."""
        widget = self.plotter.interactor
        ratio = widget.devicePixelRatioF()
        x, y = pos.x() * ratio, (widget.height() - pos.y()) * ratio - 1
        for actor in self._overlays:  # linework must not be picked as surface
            actor.SetVisibility(False)
        self.plotter.render()
        renderer = self.plotter.renderer
        picker = vtk.vtkWorldPointPicker()
        picker.Pick(x, y, 0, renderer)
        depth = renderer.GetZ(int(x), int(y))
        for actor in self._overlays:
            actor.SetVisibility(True)
        self.plotter.render()
        if depth >= 1.0:
            return None
        local = np.array(picker.GetPickPosition())
        if not self.model.is_mesh:  # snap to a measured point
            local = np.array(self.model.data.points[self.model.data.find_closest_point(local)],
                             float)
        return local + self.model.origin

    def _feature_at(self, world: np.ndarray) -> int | None:
        camera = self.plotter.camera
        tolerance = 0.012 * np.linalg.norm(np.subtract(camera.position, camera.focal_point))
        target = world - self.model.origin
        best, found = tolerance, None
        for i, f in enumerate(self.state.project.features):
            layer = self.state.project.layer(f.layer)
            if not layer or not layer.visible:
                continue
            pts = self._local(f.vertices)
            if f.kind == KIND_POLYGON:
                pts = np.vstack([pts, pts[:1]])
            for a, b in zip(pts, pts[1:] if len(pts) > 1 else pts):
                ab = b - a
                t = np.clip(np.dot(target - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
                d = np.linalg.norm(target - (a + t * ab))
                if d < best:
                    best, found = d, i
        return found

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.Type.KeyPress:
            actions = {Qt.Key.Key_Return: self.state.finish, Qt.Key.Key_Enter: self.state.finish,
                       Qt.Key.Key_Escape: self.state.cancel,
                       Qt.Key.Key_Backspace: self.state.undo_vertex,
                       Qt.Key.Key_Delete: self.state.delete_selected}
            if event.key() in actions:
                actions[event.key()]()
                return True
        elif kind == QEvent.Type.MouseButtonPress:
            self._press = event.position()
        elif kind == QEvent.Type.MouseButtonRelease and self._press is not None:
            moved = (event.position() - self._press).manhattanLength()
            self._press = None
            # Let VTK finish its own rotate/zoom first; only plain clicks draw.
            if moved <= CLICK_SLOP and self.model is not None:
                if event.button() == Qt.MouseButton.RightButton:
                    self.state.finish()
                elif event.button() == Qt.MouseButton.LeftButton:
                    self._click(event.position())
        return False

    def _click(self, pos: QPointF):
        if not (self.state.drawing or self.state.tool == TOOL_SELECT):
            return
        world = self._surface_point(pos)
        if world is None:
            return
        if self.state.drawing:
            self.state.add_vertex(*(float(v) for v in world))
        else:
            self.state.select(self._feature_at(world))

    def shutdown(self):
        self.plotter.close()
