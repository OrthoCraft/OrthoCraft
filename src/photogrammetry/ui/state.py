"""The open project and the drawing state, shared by every view."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from photogrammetry.core.project import (KIND_LINE, KIND_POINT, KIND_POLYGON, Feature, Project)
from photogrammetry.core.raster import Raster

TOOL_PAN = "pan"
TOOL_SELECT = "select"
MIN_VERTICES = {KIND_LINE: 2, KIND_POLYGON: 3, KIND_POINT: 1}


class AppState(QObject):
    project_replaced = Signal()
    photos_changed = Signal()
    points_changed = Signal()
    crs_changed = Signal()
    products_changed = Signal()
    features_changed = Signal()  # includes layers, draft and selection
    modified_changed = Signal()
    message = Signal(str)

    def __init__(self):
        super().__init__()
        self.project = Project()
        self.path: Path | None = None
        self.modified = False
        self.tool = TOOL_PAN
        self.active_layer = self.project.layers[0].name
        self.draft: list[list[float | None]] = []
        self.selected: int | None = None
        self._dsm: Raster | None = None

    def set_project(self, project: Project, path: Path | None) -> None:
        self.project, self.path = project, path
        self.draft, self.selected, self._dsm = [], None, None
        if not project.layer(self.active_layer) and project.layers:
            self.active_layer = project.layers[0].name
        self.project_replaced.emit()
        self.set_modified(False)

    def set_modified(self, value: bool = True) -> None:
        self.modified = value
        self.modified_changed.emit()

    def touch(self, signal) -> None:
        """Record an edit and tell the views that care."""
        signal.emit()
        self.set_modified()

    # Elevation -----------------------------------------------------------

    def dsm(self) -> Raster | None:
        path = self.project.products.dsm
        if not path or not Path(path).exists():
            return None
        if self._dsm is None or self._dsm.path != path:
            self._dsm = Raster(path)
        return self._dsm

    def elevation(self, e: float, n: float) -> float | None:
        dsm = self.dsm()
        return None if dsm is None else dsm.sample(e, n)

    # Drawing -------------------------------------------------------------

    @property
    def drawing(self) -> bool:
        return self.tool in MIN_VERTICES

    def set_tool(self, tool: str) -> None:
        if tool != self.tool:
            self.draft = []
            self.tool = tool
            if tool != TOOL_SELECT:
                self.selected = None
            self.features_changed.emit()

    def add_vertex(self, e: float, n: float, z: float | None) -> None:
        if not self.drawing:
            return
        layer = self.project.layer(self.active_layer)
        if layer is None:
            self.message.emit("Add a layer before drawing.")
            return
        layer.visible = True
        self.draft.append([e, n, z])
        if self.tool == KIND_POINT:
            self.finish()
        else:
            self.features_changed.emit()

    def finish(self) -> None:
        if not self.drawing or not self.draft:
            return
        if len(self.draft) < MIN_VERTICES[self.tool]:
            self.message.emit(f"A {self.tool} needs at least {MIN_VERTICES[self.tool]} vertices.")
            return
        self.project.features.append(Feature(self.active_layer, self.tool, self.draft))
        self.draft = []
        self.touch(self.features_changed)

    def undo_vertex(self) -> None:
        if self.draft:
            self.draft.pop()
            self.features_changed.emit()

    def cancel(self) -> None:
        self.draft, self.selected = [], None
        self.features_changed.emit()

    def select(self, index: int | None) -> None:
        self.selected = index
        self.features_changed.emit()

    def delete_selected(self) -> None:
        if self.selected is not None:
            del self.project.features[self.selected]
            self.selected = None
            self.touch(self.features_changed)
