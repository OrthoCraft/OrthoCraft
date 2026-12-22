"""Ground control manager: coordinates, roles and marks on photos."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog, QHBoxLayout,
                               QHeaderView, QInputDialog, QListWidget, QListWidgetItem,
                               QMessageBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from photogrammetry.core import crs as crs_mod
from photogrammetry.core import gcp
from photogrammetry.core.project import ROLE_CHECK, ROLE_CONTROL, ROLE_OFF, ROLES, GroundPoint

from .crs_dialog import CrsDialog
from .image_marker import ImageMarker
from .map_view import MapView
from .state import AppState
from .widgets import Card, button, muted

ROLE_TITLES = {ROLE_CONTROL: "Control", ROLE_CHECK: "Check", ROLE_OFF: "Disabled"}
NAME, NORTHING, EASTING, ELEV, ROLE, ACC_H, ACC_V, DESC, MARKS = range(9)
NUMBERS = {NORTHING: "n", EASTING: "e", ELEV: "z", ACC_H: "acc_h", ACC_V: "acc_v"}


class GcpPage(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        ground = Card("Ground Points")
        bar = QHBoxLayout()
        self.crs_button = button("", self.choose_crs, primary=True)
        bar.addWidget(self.crs_button)
        bar.addWidget(button("Import points…", self.import_points))
        bar.addWidget(button("Export…", self.export_points))
        bar.addWidget(button("Add point", self.add_point))
        bar.addWidget(button("Delete selected", self.delete_selected))
        self.summary = muted()
        self.summary.setWordWrap(False)
        bar.addWidget(self.summary, 1, Qt.AlignmentFlag.AlignRight)
        ground.body.addLayout(bar)

        self.table = QTableWidget(0, 9)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(DESC, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._edited)
        self.table.currentCellChanged.connect(lambda r, c, pr, pc: r != pr and self._show_point())
        ground.body.addWidget(self.table, 1)

        plan = Card("Site Plan")
        self.map = MapView(state, linework=False, photos=True)
        self.map.placeholder = "Ground points appear here"
        self.map.point_clicked.connect(self._select_name)
        plan.body.addWidget(self.map, 1)
        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(ground)
        left.addWidget(plan)
        left.setSizes([440, 340])

        marking = Card("Mark the Point on Photos")
        self.photo_list = QListWidget()
        self.photo_list.setMaximumHeight(150)
        self.photo_list.currentItemChanged.connect(lambda *_: self._show_photo())
        marking.body.addWidget(self.photo_list)
        self.marker = ImageMarker()
        self.marker.marked.connect(self._mark)
        self.marker.cleared.connect(self._unmark)
        marking.body.addWidget(self.marker, 1)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(marking)
        split.setSizes([880, 440])
        box.addWidget(split, 1)

        for signal in (state.project_replaced, state.points_changed, state.photos_changed,
                       state.crs_changed):
            signal.connect(self.refresh)
        state.project_replaced.connect(self.map.fit)
        self.refresh()

    # Table ---------------------------------------------------------------

    def current_point(self) -> GroundPoint | None:
        row = self.table.currentRow()
        points = self.state.project.points
        return points[row] if 0 <= row < len(points) else None

    def refresh(self) -> None:
        project = self.state.project
        cs = project.crs
        u, d = cs.unit, cs.decimals
        self.crs_button.setText(f"{cs.name}  ({cs.unit})…")
        self.table.blockSignals(True)
        row_now = self.table.currentRow()
        self.table.setHorizontalHeaderLabels(
            ["Point", f"Northing ({u})", f"Easting ({u})", f"Elevation ({u})", "Role",
             f"Acc. H ({u})", f"Acc. V ({u})", "Description", "Marks"])
        self.table.setRowCount(len(project.points))
        problems = 0
        for row, p in enumerate(project.points):
            problem = crs_mod.point_area_problem(cs, p.e, p.n)
            problems += problem is not None
            values = {NAME: p.name, NORTHING: f"{p.n:.{d}f}", EASTING: f"{p.e:.{d}f}",
                      ELEV: f"{p.z:.{d}f}", ACC_H: f"{p.acc_h:g}", ACC_V: f"{p.acc_v:g}",
                      DESC: p.description, MARKS: str(len(p.marks))}
            for col, value in values.items():
                item = QTableWidgetItem(("⚠ " if col == NAME and problem else "") + value)
                if col == NAME and problem:
                    item.setToolTip(f"{p.name} is {problem}")
                if col == MARKS:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if col in NUMBERS or col == MARKS:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, item)
            role = QComboBox()
            for key in ROLES:
                role.addItem(ROLE_TITLES[key], key)
            role.setCurrentIndex(ROLES.index(p.role))
            role.currentIndexChanged.connect(lambda i, point=p: self._set_role(point, ROLES[i]))
            self.table.setCellWidget(row, ROLE, role)
        self.table.blockSignals(False)
        if 0 <= row_now < len(project.points):
            self.table.setCurrentCell(row_now, max(self.table.currentColumn(), 0))
        control = sum(p.role == ROLE_CONTROL for p in project.points)
        check = sum(p.role == ROLE_CHECK for p in project.points)
        text = f"{control} control, {check} check"
        if problems:
            text += f"   ⚠ {problems} outside the zone"
        self.summary.setText(text)
        self._show_point()
        self.map.refresh()

    def _set_role(self, point: GroundPoint, role: str) -> None:
        point.role = role
        self.state.touch(self.state.points_changed)

    def _edited(self, item) -> None:
        row, col = item.row(), item.column()
        point = self.state.project.points[row]
        text = item.text().removeprefix("⚠ ").strip()
        if col in NUMBERS:
            try:
                value = float(text.replace(",", ""))
                if not math.isfinite(value) or (col in (ACC_H, ACC_V) and value <= 0):
                    raise ValueError
                setattr(point, NUMBERS[col], value)
            except ValueError:
                self.state.message.emit(f"'{text}' isn't a valid value.")
                self.refresh()
                return
        elif col == NAME:
            if not text or any(p is not point and p.name == text for p in self.state.project.points):
                self.state.message.emit("Point names must be unique and not empty.")
                self.refresh()
                return
            # Results are keyed by point name.
            results = self.state.project.results.points
            if point.name in results:
                results[text] = results.pop(point.name)
            point.name = text
        elif col == DESC:
            point.description = text
        self.state.touch(self.state.points_changed)

    def _select_name(self, name: str) -> None:
        for row, p in enumerate(self.state.project.points):
            if p.name == name:
                self.table.setCurrentCell(row, NAME)

    # Actions -------------------------------------------------------------

    def choose_crs(self) -> None:
        project = self.state.project
        dialog = CrsDialog(project, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        new = dialog.result_system()
        old = project.crs
        if new == old:
            return
        has_coordinates = project.points or project.features or project.results.cameras
        products = any((project.products.orthomosaic, project.products.dsm,
                        project.products.point_cloud, project.products.mesh))
        if has_coordinates or products:
            if QMessageBox.question(
                    self, "Change coordinate system",
                    "Existing points, linework and products are not converted; their numbers "
                    f"will be read as {new.name}. Change anyway?"
            ) != QMessageBox.StandardButton.Yes:
                return
        project.crs = new
        self.state.touch(self.state.crs_changed)
        self.map.fit()

    def add_point(self) -> None:
        points = self.state.project.points
        names = {p.name for p in points}
        i = len(points) + 1
        while f"GCP-{i}" in names:
            i += 1
        last = points[-1] if points else None
        points.append(GroundPoint(f"GCP-{i}", last.e if last else 0.0, last.n if last else 0.0,
                                  last.z if last else 0.0))
        self.state.touch(self.state.points_changed)
        self.table.setCurrentCell(len(points) - 1, NAME)

    def delete_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not rows:
            return
        points = self.state.project.points
        marked = sum(len(points[r].marks) for r in rows)
        if marked and QMessageBox.question(
                self, "Delete points", f"Delete {len(rows)} points and their {marked} photo marks?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self.state.project.points = [p for i, p in enumerate(points) if i not in rows]
        self.table.setCurrentCell(-1, -1)
        self.state.touch(self.state.points_changed)

    def import_points(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import points", "",
                                              "Point files (*.csv *.txt *.pts);;All files (*)")
        if not path:
            return
        rows = gcp.read_rows(path)
        if not rows:
            QMessageBox.information(self, "Import points", "That file is empty.")
            return
        order = gcp.header_order(rows[0])
        if order is None:
            choice, ok = QInputDialog.getItem(
                self, "Column order", f"First line: {', '.join(rows[0])}", list(gcp.ORDERS), 0, False)
            if not ok:
                return
            order = gcp.ORDERS[choice]
        points, problems = gcp.parse(rows, order)
        existing = {p.name: p for p in self.state.project.points}
        clashes = [p.name for p in points if p.name in existing]
        if clashes and QMessageBox.question(
                self, "Import points",
                f"Update the coordinates of {len(clashes)} points that already exist?"
        ) != QMessageBox.StandardButton.Yes:
            points = [p for p in points if p.name not in existing]
        for p in points:
            old = existing.get(p.name)
            if old:
                old.e, old.n, old.z = p.e, p.n, p.z
                old.description = p.description or old.description
            else:
                self.state.project.points.append(p)
        if points:
            self.state.touch(self.state.points_changed)
            self.map.fit()
        self.state.message.emit(f"Imported {len(points)} points from {Path(path).name}")
        if problems:
            QMessageBox.warning(self, "Import points", "\n".join(problems[:15]))

    def export_points(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export points (PNEZD)", "points.csv",
                                              "CSV (*.csv)")
        if path:
            try:
                gcp.export_pnezd(self.state.project, path)
            except OSError as exc:
                QMessageBox.critical(self, "Export points", str(exc))

    # Marking -------------------------------------------------------------

    def _show_point(self) -> None:
        point = self.current_point()
        previous = self.photo_list.currentItem()
        previous = previous.data(Qt.ItemDataRole.UserRole) if previous else None
        self.map.highlight_point = point.name if point else None
        self.map.update()
        self.photo_list.blockSignals(True)
        self.photo_list.clear()
        if point:
            cs = self.state.project.crs
            ranked = []
            for photo in self.state.project.photos:
                pos = crs_mod.photo_position(photo, cs)
                distance = math.hypot(pos[0] - point.e, pos[1] - point.n) if pos else math.inf
                ranked.append((photo.path not in point.marks, distance, photo))
            for unmarked, distance, photo in sorted(ranked, key=lambda x: x[:2]):
                text = photo.name + ("" if unmarked else "  ✓ marked")
                if math.isfinite(distance):
                    text += f"   {distance:,.0f} {cs.unit} away"
                item = QListWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, photo.path)
                self.photo_list.addItem(item)
                if photo.path == previous:
                    self.photo_list.setCurrentItem(item)
            if not self.photo_list.currentItem() and self.photo_list.count():
                self.photo_list.setCurrentRow(0)
        self.photo_list.blockSignals(False)
        self._show_photo()

    def _show_photo(self) -> None:
        point, item = self.current_point(), self.photo_list.currentItem()
        if not point or not item:
            self.marker.show_image(None)
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        self.marker.show_image(path, point.marks.get(path))

    def _mark(self, x: float, y: float) -> None:
        self._store_mark([x, y])

    def _unmark(self) -> None:
        self._store_mark(None)

    def _store_mark(self, value) -> None:
        """Update in place so the photo keeps its zoom while marking."""
        point, item = self.current_point(), self.photo_list.currentItem()
        if not point or not item:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        if value:
            point.marks[path] = value
        else:
            point.marks.pop(path, None)
        text = item.text().replace("  ✓ marked", "")
        if value:
            name = Path(path).name
            text = name + "  ✓ marked" + text[len(name):]
        item.setText(text)
        self.table.blockSignals(True)
        self.table.item(self.table.currentRow(), MARKS).setText(str(len(point.marks)))
        self.table.blockSignals(False)
        self.state.set_modified()
