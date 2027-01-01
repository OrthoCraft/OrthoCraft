"""The Fine Detail panel beside the 3D View: outline curbs and walls, and measure them again."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractButton, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox)

from photogrammetry.core import area, finedetail
from photogrammetry.core.options import DenseOptions
from photogrammetry.core.preview import ORTHO_STALE
from photogrammetry.core.project import KIND_POLYGON, Layer
from photogrammetry.pipeline import dense
from photogrammetry.pipeline.align import work_folder

from . import theme
from .dense_options import HELP, segment_line
from .state import TOOL_PAN, AppState
from .widgets import Card, button, muted
from .workers import run_task

CLICK = ("Click around the curb. Right-click takes back the last point. Click the first point, "
         "or press Space or Enter, to close the outline.")


class FinePanel(Card):
    zoom_requested = Signal(int)  # number in project.features
    drawing = Signal()  # Draw Outline was pressed

    def __init__(self, state: AppState):
        super().__init__("Fine Detail")
        self.state = state
        self.setFixedWidth(330)
        self._rows: dict = {}  # for segment_line
        column = self.body
        column.addWidget(self._words("Outline a curb or wall to measure it again on the full "
                                     "size photos."))
        self.draw = button("Draw Outline", self._draw, primary=True)
        self.draw.setToolTip(HELP["fine"])
        column.addWidget(self.draw)
        self.hint = QLabel(wordWrap=True)
        theme.set_tone(self.hint, "strong")
        column.addWidget(self.hint)
        column.addWidget(muted("Outlines"))
        self.list = QListWidget()
        self.list.currentRowChanged.connect(lambda _: self._enable())
        self.list.itemDoubleClicked.connect(lambda _: self._zoom())
        column.addWidget(self.list, 1)
        line = QHBoxLayout()
        self.zoom = button("Zoom To", self._zoom)
        self.delete = button("Delete", self._delete)
        self.delete.setObjectName("danger")
        self.delete.setToolTip("Removes the outline. Points already added stay in the cloud.")
        line.addWidget(self.zoom)
        line.addWidget(self.delete)
        column.addLayout(line)
        segment_line(self, column, "fine_points", "Fine Points",
                     (("fewer", "Fewer"), ("more", "More"), ("all", "All")))
        segment_line(self, column, "blend", "Edge Blend",
                     ((0.1524, "0.5 ft"), (0.3048, "1 ft"), (0.4572, "1.5 ft")))
        self.add = button("Add Fine Detail", self._add, primary=True)
        column.addWidget(self.add)
        self.note = self._words("")
        column.addWidget(self.note)
        for b in self.findChildren(QAbstractButton):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space belongs to drawing
        state.features_changed.connect(self.reload)
        state.project_replaced.connect(self.reload)
        state.products_changed.connect(self.reload)
        state.crs_changed.connect(self.reload)
        state.line_finished.connect(self._finished)

    @staticmethod
    def _words(text: str):
        label = muted(text)
        label.setWordWrap(True)
        return label

    def _cloud(self) -> str:
        path = self.state.project.products.dense
        return path if path and Path(path).exists() else ""

    def reload(self) -> None:
        row = self.list.currentRow()
        finedetail.name_outlines(self.state.project)
        self._label_blend()
        options = DenseOptions.of(self.state.project)
        for name, (chips, values) in self._rows.items():
            value = getattr(options, name)
            chips.setCurrentIndex(values.index(value) if value in values else 0)
        cloud = self._cloud()
        done = finedetail.measured(cloud) if cloud else set()
        self.list.clear()
        for index, feature in finedetail.outlines(self.state.project):
            said = "\u2713 In Cloud" if finedetail.key(feature) in done else "Not Added Yet"
            item = QListWidgetItem(f"{feature.name}    {said}")
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.list.addItem(item)
        self.list.setCurrentRow(min(row, self.list.count() - 1))
        drawing = self.state.tool == KIND_POLYGON and self.state.active_layer == area.FINE
        self.hint.setText(CLICK if drawing else "")
        self.hint.setVisible(drawing)
        self._enable()

    def _enable(self) -> None:
        chosen = self.list.currentItem() is not None
        self.zoom.setEnabled(chosen)
        self.delete.setEnabled(chosen)
        why = ("Run Dense Point Cloud first." if not self._cloud() else
               "Draw an outline first." if not self.list.count() else "")
        self.add.setEnabled(not why)
        self.add.setToolTip(why or "Measures the outlines on the full size photos and swaps those "
                                   "points into the cloud.")

    def _label_blend(self) -> None:
        """Edge Blend widths are kept in metres; show them in the project's unit."""
        metric = self.state.project.crs.unit == "m"
        chips, values = self._rows["blend"]
        for b, value in zip(chips.findChildren(QAbstractButton), values):
            b.setText(f"{value:.2f} m" if metric else f"{round(value / 0.3048, 1):g} ft")

    def _set(self, name: str, value) -> None:
        options = DenseOptions.of(self.state.project)
        setattr(options, name, value)
        options.store(self.state.project)
        self.state.set_modified()

    def _draw(self) -> None:
        project = self.state.project
        if project.layer(area.FINE) is None:
            project.layers.append(Layer(area.FINE, "#00e5ff"))
            self.state.set_modified()
        self.state.active_layer = area.FINE
        self.state.set_tool(KIND_POLYGON)
        self.state.features_changed.emit()
        self.drawing.emit()

    def _finished(self, index: int) -> None:
        if self.isVisible() and self.state.project.features[index].layer == area.FINE:
            self.state.set_tool(TOOL_PAN)  # one outline for each press of Draw Outline

    def _index(self) -> int | None:
        item = self.list.currentItem()
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    def _zoom(self) -> None:
        if self._index() is not None:
            self.zoom_requested.emit(self._index())

    def _delete(self) -> None:
        index = self._index()
        if index is None:
            return

        def remove():
            del self.state.project.features[index]
            self.state.selected = self.state.vertex = None
        self.state.edit(remove)
        self.note.setText("Outline deleted. Points it already added stay in the cloud.")

    def _add(self) -> None:
        project = self.state.project
        if not self._cloud() or self.state.processing:
            return
        self.state.set_tool(TOOL_PAN)
        snapshot = copy.deepcopy(project)
        folder = work_folder(self.state.path)
        done = run_task(self, "Adding fine detail",
                        lambda p: dense.run(snapshot, folder, p, patch_only=True), cancellable=True)
        if done is None or self.state.project is not project:
            return
        missed = snapshot.settings.get("fine_missed", [])
        if missed:
            said = (f"No fine detail was found in {', '.join(missed)}. "
                    "Its points were kept as they were.")
            QMessageBox.warning(self, "Fine Detail", said)
            if len(missed) == len(finedetail.outlines(snapshot)):  # the cloud is as it was
                self.note.setText(said)
                return
        if project.products.orthomosaic:  # it can use the new surface
            project.settings[ORTHO_STALE] = True
        self.state.touch(self.state.products_changed)
        self.note.setText("Fine detail added. Run Orthomosaic again to use it there.")
