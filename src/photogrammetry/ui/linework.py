"""Drawing tools, layers and DXF export, shared by the map and 3D views."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QColorDialog, QFileDialog, QGridLayout, QHBoxLayout,
                               QInputDialog, QListWidget, QListWidgetItem, QMessageBox,
                               QVBoxLayout, QWidget)

from photogrammetry.core import dxf
from photogrammetry.core.project import KIND_LINE, KIND_POINT, KIND_POLYGON, Layer

from .state import TOOL_PAN, TOOL_SELECT, AppState
from .widgets import Card, button, chip, muted

TOOLS = ((TOOL_PAN, "Navigate"), (TOOL_SELECT, "Select"), (KIND_LINE, "Line"),
         (KIND_POLYGON, "Polygon"), (KIND_POINT, "Point"))


def swatch(color: str) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(QColor(color))
    return QIcon(pix)


class LineworkPanel(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.setFixedWidth(270)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)

        draw = Card("Draw")
        grid = QGridLayout()
        self.tools = QButtonGroup(self)
        for i, (key, title) in enumerate(TOOLS):
            b = chip(title)
            b.setChecked(key == state.tool)
            b.setProperty("tool", key)
            self.tools.addButton(b)
            grid.addWidget(b, i // 2, i % 2)
        self.tools.buttonClicked.connect(lambda b: state.set_tool(b.property("tool")))
        draw.body.addLayout(grid)
        row = QHBoxLayout()
        self.finish = button("Finish", state.finish, primary=True)
        self.undo = button("Undo vertex", state.undo_vertex)
        row.addWidget(self.finish)
        row.addWidget(self.undo)
        draw.body.addLayout(row)
        self.delete = button("Delete selected", state.delete_selected)
        draw.body.addWidget(self.delete)
        draw.body.addWidget(muted("Right-click or Enter finishes a line. Backspace removes a "
                                  "vertex, Esc cancels."))
        column.addWidget(draw)

        layers = Card("Layers")
        self.layers = QListWidget()
        self.layers.currentItemChanged.connect(self._activate)
        self.layers.itemChanged.connect(self._toggle)
        self.layers.itemDoubleClicked.connect(self._recolor)
        layers.body.addWidget(self.layers, 1)
        row = QHBoxLayout()
        row.addWidget(button("Add", self._add_layer))
        row.addWidget(button("Remove", self._remove_layer))
        layers.body.addLayout(row)
        layers.body.addWidget(button("Export DXF for Civil 3D…", self.export_dxf, primary=True))
        column.addWidget(layers, 1)

        state.features_changed.connect(self.refresh)
        state.project_replaced.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        state = self.state
        for b in self.tools.buttons():
            b.setChecked(b.property("tool") == state.tool)
        self.finish.setEnabled(len(state.draft) > 0)
        self.undo.setEnabled(len(state.draft) > 0)
        self.delete.setEnabled(state.selected is not None)
        counts: dict[str, int] = {}
        for f in state.project.features:
            counts[f.layer] = counts.get(f.layer, 0) + 1
        self.layers.blockSignals(True)
        self.layers.clear()
        for layer in state.project.layers:
            item = QListWidgetItem(swatch(layer.color), f"{layer.name}  ({counts.get(layer.name, 0)})")
            item.setData(Qt.ItemDataRole.UserRole, layer.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if layer.visible else Qt.CheckState.Unchecked)
            self.layers.addItem(item)
            if layer.name == state.active_layer:
                self.layers.setCurrentItem(item)
        self.layers.blockSignals(False)

    def _activate(self, item, _previous) -> None:
        if item:
            self.state.active_layer = item.data(Qt.ItemDataRole.UserRole)

    def _toggle(self, item) -> None:
        layer = self.state.project.layer(item.data(Qt.ItemDataRole.UserRole))
        visible = item.checkState() == Qt.CheckState.Checked
        if layer and layer.visible != visible:
            layer.visible = visible
            self.state.selected = None
            self.state.touch(self.state.features_changed)

    def _recolor(self, item) -> None:
        layer = self.state.project.layer(item.data(Qt.ItemDataRole.UserRole))
        color = QColorDialog.getColor(QColor(layer.color), self, "Layer colour")
        if color.isValid():
            layer.color = color.name()
            self.state.touch(self.state.features_changed)

    def _add_layer(self) -> None:
        name, ok = QInputDialog.getText(self, "New layer", "Layer name")
        name = name.strip()
        if not ok or not name:
            return
        # Characters AutoCAD rejects in layer names.
        if any(c in '<>/\\":;?*|=,`' for c in name):
            QMessageBox.warning(self, "New layer", "That name has characters AutoCAD doesn't allow.")
        elif any(x.name.lower() == name.lower() for x in self.state.project.layers):
            QMessageBox.warning(self, "New layer", "A layer with that name already exists.")
        else:
            self.state.project.layers.append(Layer(name, "#ffffff"))
            self.state.active_layer = name
            self.state.touch(self.state.features_changed)

    def _remove_layer(self) -> None:
        project, name = self.state.project, self.state.active_layer
        layer = project.layer(name)
        if not layer:
            return
        count = sum(f.layer == name for f in project.features)
        if count and QMessageBox.question(
                self, "Remove layer", f"Remove {name} and the {count} features on it?"
        ) != QMessageBox.StandardButton.Yes:
            return
        project.layers.remove(layer)
        project.features = [f for f in project.features if f.layer != name]
        self.state.selected, self.state.draft = None, []
        self.state.active_layer = project.layers[0].name if project.layers else ""
        self.state.touch(self.state.features_changed)

    def export_dxf(self) -> None:
        project = self.state.project
        if not project.features:
            QMessageBox.information(self, "Export DXF", "There is no linework to export yet.")
            return
        start = str((self.state.path.parent if self.state.path else Path.home())
                    / f"{project.name} linework.dxf")
        path, _ = QFileDialog.getSaveFileName(self, "Export DXF", start, "DXF (*.dxf)")
        if not path:
            return
        try:
            counts = dxf.export_dxf(project, path)
        except OSError as exc:
            QMessageBox.critical(self, "Export DXF", str(exc))
            return
        note = f"Exported {counts['3d']} 3D features"
        if counts["2d"]:
            note += f" and {counts['2d']} flat ones (no elevation on every vertex)"
        self.state.message.emit(f"{note} to {path}")

