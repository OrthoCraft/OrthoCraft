"""Ground control manager: coordinates, roles and marks on photos."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QLineEdit,
                               QHeaderView, QListWidget, QListWidgetItem,
                               QMessageBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from photogrammetry.core.report import rms_off
from photogrammetry.core import crs as crs_mod
from photogrammetry.core import gcp
from photogrammetry.core.log import INFO
from photogrammetry.core.predict import Predictor
from photogrammetry.core.project import (ROLE_CHECK, ROLE_CONTROL, ROLE_OFF, ROLES, UNITS,
                                         USE_BOTH, USE_HEIGHT, USE_POSITION, USES,
                                         GroundPoint)
from photogrammetry.pipeline import align, automark

from . import theme
from . import actions
from .crs_dialog import CrsDialog
from .image_marker import ImageMarker
from .point_card import legend_row
from .import_points import ImportPointsDialog
from .map_view import MapView
from .state import AppState
from .widgets import Card, ChipRow, button, chip, muted, scroll_below_header

ROLE_TITLES = {ROLE_CONTROL: "Control", ROLE_CHECK: "Check", ROLE_OFF: "Off"}
ROLE_SHORT = {ROLE_CONTROL: "Ctrl", ROLE_CHECK: "Chk", ROLE_OFF: "Off"}  # in the table
ENOUGH, GOOD = 3, 5  # marks per point
DISAGREES = 3.0      # metres; camera errors alone reach about 2 m before alignment
FEW_COLOR, ENOUGH_COLOR, GOOD_COLOR = "#fdefc6", "#dff0e1", "#a3d3ad"
BAD_COLOR, BAD_TEXT = "#fbe0da", "#8c3024"
NAME, MARKS, NORTHING, EASTING, ELEV, ROLE, USE, ACC_H, ACC_V, DESC = range(10)
ERR_E, ERR_N, ERR_H, MISS = range(10, 14)
USE_CHIPS = ((USE_BOTH, "XYZ", "Both: Position and Height"), (USE_POSITION, "XY", "Position Only"),
             (USE_HEIGHT, "Z", "Height Only"))
COORDINATES = (NORTHING, EASTING, ELEV, ACC_H, ACC_V, DESC)
ERRORS = (ERR_E, ERR_N, ERR_H, MISS)
MISS_LIMIT = 6.0     # pixels; after alignment a good click is within this
NUMBERS = {NORTHING: "n", EASTING: "e", ELEV: "z", ACC_H: "acc_h", ACC_V: "acc_v"}


def _swatch(role: str) -> QIcon:
    """The point's shape and colour, as on the map."""
    picture = QPixmap(32, 32)
    picture.fill(Qt.GlobalColor.transparent)
    qp = QPainter(picture)
    qp.setRenderHint(QPainter.RenderHint.Antialiasing)
    qp.setPen(QPen(QColor("white"), 3))
    qp.setBrush(QColor({ROLE_CONTROL: theme.CONTROL_PIN,
                        ROLE_CHECK: theme.CHECK_PIN}.get(role, theme.OFF_PIN)))
    if role == ROLE_CHECK:
        qp.drawRect(QRectF(5, 5, 22, 22))
    else:
        qp.drawPolygon(QPolygonF([QPointF(16, 3), QPointF(29, 27), QPointF(3, 27)]))
    qp.end()
    return QIcon(picture)


class GcpPage(QWidget):
    next_requested = Signal()
    report_requested = Signal()

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        ground = Card("Ground Points")
        bar = QHBoxLayout()
        self.crs_button = button("", self.choose_crs, primary=True)
        bar.addWidget(self.crs_button)
        bar.addWidget(button("Import Points", self.import_points))
        bar.addWidget(button("Export", self.export_points))
        bar.addWidget(button("Add Point", self.add_point))
        delete = button("Delete Selected", self.delete_selected)
        delete.setObjectName("danger")
        bar.addWidget(delete)
        self.next_button = onward = button("Next", self.next_requested.emit)
        onward.setObjectName("next")
        bar.addWidget(onward)
        self.summary = muted()
        self.summary.setWordWrap(False)
        bar.addWidget(self.summary, 1, Qt.AlignmentFlag.AlignRight)
        ground.body.addLayout(bar)

        second = QHBoxLayout()
        self.view = ChipRow((("Coordinates", "coordinates"), ("Errors", "errors")))
        self.view.picked.connect(self._set_view)
        second.addWidget(self.view)
        self.reoptimize_button = button("Re-optimize", self.reoptimize, primary=True)
        self.reoptimize_button.setObjectName("blue")
        second.addWidget(self.reoptimize_button)
        self.report_button = button("View Quality Report", self.report_requested.emit)
        self.report_button.hide()  # shown while the calibration matches the marks
        second.addWidget(self.report_button)
        self.accuracy = muted()
        second.addWidget(self.accuracy, 1)
        ground.body.addLayout(second)
        self._seen_results = None  # to show errors when new ones arrive
        self._cameras: dict = {}  # as calibration found them

        self.table = QTableWidget(0, MISS + 1)
        self.table.setObjectName("points")  # its chosen row is marked more strongly
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        scroll_below_header(self.table)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setWordWrap(False)
        self.table.itemChanged.connect(self._edited)
        self.table.currentCellChanged.connect(lambda r, c, pr, pc: r != pr and self._show_point())
        ground.body.addWidget(self.table, 1)
        self.reason = QLineEdit(maxLength=120)
        self.reason.setToolTip("Printed in the Quality Report beside this point")
        self.reason.editingFinished.connect(self._set_reason)
        self.reason.hide()
        self._reason_point: GroundPoint | None = None
        ground.body.addWidget(self.reason)
        self.readiness = muted()
        ground.body.addWidget(self.readiness)

        plan = Card("Site Plan")
        self.map = MapView(state, linework=False, photos=True, basemap=True)
        self.map.placeholder = "Ground points appear here"
        self.map.dot_radius = 4  # smaller, so the control points stand out
        self.map.point_clicked.connect(self._select_name)
        self.map.photo_clicked.connect(self._select_camera)
        self.map.photos_boxed.connect(self.toggle_cameras)
        plan.body.addWidget(self.map, 1)
        options = QHBoxLayout()
        satellite = chip("Satellite")
        satellite.setChecked(True)
        satellite.toggled.connect(self.map.set_imagery)
        options.addWidget(satellite)
        cameras = chip("Cameras")
        cameras.setChecked(True)
        cameras.toggled.connect(self._show_cameras)
        options.addWidget(cameras)
        options.addWidget(muted("Shift+drag a box over cameras to turn them off or on."), 1)
        plan.body.addLayout(options)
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
        self.marker.step.connect(self._step_photo)
        self.marker.ready.connect(self._read_ahead)
        marking.body.addWidget(self.marker, 1)
        legend = legend_row()
        legend.addStretch(1)
        bring = button("Import Marks", self.import_marks)
        bring.setToolTip("Load a csv or txt marks file onto the points "
                         "with the same names")
        legend.addWidget(bring)
        save = button("Export Marks", self.export_marks)
        save.setToolTip("Save every point's photo marks as a csv or txt file")
        legend.addWidget(save)
        marking.body.addLayout(legend)
        self.live = muted()
        self.live.setTextFormat(Qt.TextFormat.RichText)
        marking.body.addWidget(self.live)
        self._was: tuple | None = None  # differences before the last click
        below = QHBoxLayout()
        self.auto_button = button("Auto-Mark", self.auto_mark)
        self.auto_button.setObjectName("blue")
        below.addWidget(self.auto_button)
        self.clear_auto_button = button("Clear Auto", self.clear_auto)
        self.clear_auto_button.setToolTip("Remove this point's automatic marks, keeping yours")
        below.addWidget(self.clear_auto_button)
        self.clear_all_button = button("Clear All", self.clear_all)
        self.clear_all_button.setObjectName("danger")
        self.clear_all_button.setToolTip("Remove both your marks and the automatic ones")
        below.addWidget(self.clear_all_button)
        self.show_all = chip("Show All Photos")
        self.show_all.toggled.connect(lambda _: self._show_point())
        below.addWidget(self.show_all)
        self.marking_hint = muted()
        below.addWidget(self.marking_hint, 1)
        marking.body.addLayout(below)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(marking)
        # The photo gets all the width the table and buttons can spare.
        split.setChildrenCollapsible(False)
        split.setStretchFactor(1, 1)
        split.setSizes([1, 100_000])
        box.addWidget(split, 1)

        for signal in (state.project_replaced, state.points_changed, state.photos_changed,
                       state.crs_changed, state.products_changed):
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
        self.crs_button.setText(f"{cs.name}  ({cs.unit})")
        self.table.blockSignals(True)
        row_now = self.table.currentRow()
        self.table.setHorizontalHeaderLabels(
            ["Point", "Marks", f"Northing ({u})", f"Easting ({u})", f"Elevation ({u})", "Role", "Use",
             "Acc. H", "Acc. V", "Description", f"East off\n({u})", f"North off\n({u})",
             f"Height off\n({u})", "Miss (px)"])
        self.table.horizontalHeaderItem(ACC_H).setToolTip(
            "How accurate the survey of this point is, in each of easting and northing")
        self.table.horizontalHeaderItem(ACC_V).setToolTip(
            "How accurate the survey of this point is in height")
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
                if col == MARKS:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col in NUMBERS:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, item)
            self.table.item(row, NAME).setIcon(_swatch(p.role))
            role = ChipRow(tuple((ROLE_SHORT[key], key) for key in ROLES))
            role.setObjectName("roles")
            role.layout().setContentsMargins(4, 0, 4, 0)
            role.layout().setSpacing(2)
            for chip_button, key in zip(role.findChildren(QAbstractButton), ROLES):
                chip_button.setToolTip(ROLE_TITLES[key])
            role.setCurrentIndex(ROLES.index(p.role))
            role.picked.connect(lambda i, point=p: self._set_role(point, ROLES[i]))
            self.table.setCellWidget(row, ROLE, role)
            use = ChipRow(tuple((title, key) for key, title, _ in USE_CHIPS))
            use.setObjectName("roles")
            use.layout().setContentsMargins(4, 0, 4, 0)
            use.layout().setSpacing(2)
            for chip_button, (_, _, tip) in zip(use.findChildren(QAbstractButton), USE_CHIPS):
                chip_button.setToolTip(tip)
            use.setCurrentIndex(USES.index(p.use))
            use.picked.connect(lambda i, point=p: self._set_use(point, USES[i]))
            self.table.setCellWidget(row, USE, use)
        # Sizing to contents ignores what sits in a cell widget.
        if project.points:
            self.table.horizontalHeader().setSectionResizeMode(ROLE, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(ROLE, self.table.cellWidget(0, ROLE).sizeHint().width() + 4)
            self.table.horizontalHeader().setSectionResizeMode(USE, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(USE, self.table.cellWidget(0, USE).sizeHint().width() + 4)
        self.table.blockSignals(False)
        if 0 <= row_now < len(project.points):
            self.table.setCurrentCell(row_now, max(self.table.currentColumn(), 0))
        control = sum(p.role == ROLE_CONTROL for p in project.points)
        check = sum(p.role == ROLE_CHECK for p in project.points)
        text = f"{control} control, {check} check"
        if problems:
            text += f"   ⚠ {problems} outside the zone"
        self.summary.setText(text)
        self._show_errors()
        self._predictor = Predictor(project)
        self._show_point()
        self.map.refresh()

    # Alignment errors ------------------------------------------------------

    def _show_errors(self) -> None:
        """Fill the error columns from the last alignment."""
        project = self.state.project
        results = project.results
        d = project.crs.decimals
        self.table.blockSignals(True)
        for row, p in enumerate(project.points):
            found = results.points.get(p.name) if p.role != ROLE_OFF else None
            off = p.off(found.computed) if found else None
            values = ([f"{v:+.{d}f}" if v == v else "–" for v in off] if off else ["–"] * 3)
            values.append(f"{found.reprojection_px:.1f}"
                          if found and found.reprojection_px is not None else "–")
            for col, value in zip(ERRORS, values):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)

        aligned = results.model is not None
        key = (results.inputs, id(results)) if aligned else None
        if key != self._seen_results:
            self._seen_results = key
            self.view.setCurrentIndex(1 if aligned else 0)
        self.view.setVisible(aligned)
        calibrated = (aligned and self.state.path is not None
                      and align.has_alignment(align.work_folder(self.state.path)))
        self.reoptimize_button.setVisible(calibrated)
        self._set_view(int(aligned and self.view.currentData() == "errors"))
        self._show_accuracy()

    def _set_view(self, index: int) -> None:
        for col in COORDINATES:
            self.table.setColumnHidden(col, index == 1)
        for col in ERRORS:
            self.table.setColumnHidden(col, index == 0)
        # Spare width goes to the offsets or the description, so Miss stays narrow.
        header, Mode = self.table.horizontalHeader(), QHeaderView.ResizeMode
        for col in (DESC, ERR_E, ERR_N, ERR_H):
            wide = (col == DESC) if index == 0 else (col != DESC)
            header.setSectionResizeMode(col, Mode.Stretch if wide else Mode.ResizeToContents)

    def _show_accuracy(self) -> None:
        project = self.state.project
        results, unit, d = project.results, project.crs.unit, project.crs.decimals
        if results.model is None:
            self.accuracy.setText("")
            self.report_button.hide()
            return
        parts = []
        for role, title in ((ROLE_CONTROL, "Control"), (ROLE_CHECK, "Check")):
            flat, tall = rms_off(project, role)
            if flat is not None or tall is not None:
                said = lambda v: "–" if v is None else f"{v:.{d}f}"
                parts.append(f"{title} RMS: {said(flat)} H, {said(tall)} V")
        if parts:
            parts[-1] += f" ({unit})"
        if not results.points:
            parts.append("Mark each control point on 2 or more photos, then Re-optimize.")
        stale = results.inputs != align.fingerprint(project)
        self.report_button.setVisible(not stale)
        if stale:
            parts.insert(0, "⚠ Points or marks changed. Re-optimize to update.")
        self.accuracy.setText("   ".join(parts))

    def reoptimize(self) -> None:
        actions.reoptimize(self.state, self)

    def retheme(self) -> None:
        self.refresh()
        self._show_marks()

    def _live_misses(self) -> dict[str, dict[str, float]]:
        """Point name to {photo path: pixels between the mark and the calculated spot}."""
        project = self.state.project
        if not project.results.model:
            return {}
        cams = automark.cameras(project)
        if not cams:
            return {p.name: {path: found.marks[Path(path).name] for path in p.marks
                             if Path(path).name in found.marks}
                    for p in project.points if (found := project.results.points.get(p.name))}
        out = {}
        for p in project.points:
            if p.role != ROLE_OFF and (hit := automark.locate(cams, p.marks)):
                out[p.name] = {path: float(miss) for path, miss in hit[1].items()}
        return out

    def _miss_limit(self, measured: dict) -> float:
        misses = sorted(m for marks in measured.values() for m in marks.values())
        return max(MISS_LIMIT, 3 * misses[len(misses) // 2]) if misses else MISS_LIMIT

    def _set_role(self, point: GroundPoint, role: str) -> None:
        point.role = role
        self.state.touch(self.state.points_changed)

    def _set_use(self, point: GroundPoint, use: str) -> None:
        point.use = use
        self.state.touch(self.state.points_changed)

    def _set_reason(self) -> None:
        point, text = self._reason_point, self.reason.text().strip()
        if point is not None and point in self.state.project.points and text != point.reason:
            point.reason = text
            self.state.set_modified()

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
                        project.products.point_cloud, project.products.mesh,
                        project.products.dense))
        if has_coordinates or products:
            if QMessageBox.question(
                    self, "Change Coordinate System",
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
        text = f"Delete {len(rows)} point{'s' if len(rows) > 1 else ''}"
        text += f" and {marked} photo marks?" if marked else "?"
        Button = QMessageBox.StandardButton
        if QMessageBox.question(self, "Delete Points", text,
                                Button.Yes | Button.Cancel, Button.Cancel) != Button.Yes:
            return
        self.state.project.points = [p for i, p in enumerate(points) if i not in rows]
        self.table.setCurrentCell(-1, -1)
        self.state.touch(self.state.points_changed)

    def import_points(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Points", "",
                                              "Point files (*.csv *.txt *.pts);;All files (*)")
        if not path:
            return
        rows = gcp.read_rows(path)
        if not rows:
            QMessageBox.information(self, "Import Points", "That file is empty.")
            return
        dialog = ImportPointsDialog(self.state.project, path, rows, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.merge_points(dialog.points())
            self.state.message.emit(f"Imported points from {Path(path).name}")

    def merge_points(self, points) -> None:
        """Add new points; a point with a known name gets the new coordinates."""
        existing = {p.name: p for p in self.state.project.points}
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

    def export_points(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Points (PNEZD)", "points.csv",
                                              "CSV (*.csv)")
        if path:
            try:
                gcp.export_pnezd(self.state.project, path)
            except OSError as exc:
                QMessageBox.critical(self, "Export Points", str(exc))

    # Cameras on the site plan ---------------------------------------------

    def _show_cameras(self, on: bool) -> None:
        self.map.cameras_visible = on
        self.map.update()

    def toggle_cameras(self, indices) -> None:
        """Turn a group off, or back on if all of it is already off."""
        photos = self.state.project.photos
        enabled = not any(photos[i].enabled for i in indices)
        for i in indices:
            photos[i].enabled = enabled
        self.state.touch(self.state.photos_changed)

    def _select_camera(self, index: int) -> None:
        """Clicking a camera on the plan opens that photo for marking."""
        path = self.state.project.photos[index].path
        for attempt in range(2):
            for row in range(self.photo_list.count()):
                if self.photo_list.item(row).data(Qt.ItemDataRole.UserRole) == path:
                    self.photo_list.setCurrentRow(row)
                    return
            if attempt or self.show_all.isChecked():
                return
            self.show_all.setChecked(True)

    # Marking -------------------------------------------------------------

    def _show_point(self) -> None:
        point = self.current_point()
        self._reason_point = point
        self.reason.setVisible(point is not None and point.role == ROLE_OFF)
        if point is not None:
            self.reason.setPlaceholderText(
                f"Why is {point.name} turned off? Optional, printed in the Quality Report.")
            self.reason.setText(point.reason)
        previous = self.photo_list.currentItem()
        previous = previous.data(Qt.ItemDataRole.UserRole) if previous else None
        same_point = point is not None and point.name == self.map.highlight_point
        if not same_point:
            self._was = None
        self.map.highlight_point = point.name if point else None
        self.map.update()
        self.photo_list.blockSignals(True)
        self.photo_list.clear()
        hint = ""
        if point:
            cs = self.state.project.crs
            self._predictor = predictor = Predictor(self.state.project)
            self._cameras = automark.cameras(self.state.project)
            found, rest = [], []
            for photo in self.state.project.photos:
                marked = photo.path in point.marks
                if not photo.enabled and not marked:
                    continue
                pos = crs_mod.photo_position(photo, cs)
                distance = math.hypot(pos[0] - point.e, pos[1] - point.n) if pos else math.inf
                at = predictor.pixel(photo, point)
                off_centre = (math.hypot(at[0] - photo.width / 2, at[1] - photo.height / 2)
                              if at else math.inf)
                entry = (not marked, off_centre, distance, photo.name, photo)
                (found if marked or predictor.covers(photo, point) else rest).append(entry)
            found.sort(key=lambda x: x[:4])
            rest.sort(key=lambda x: x[:4])
            narrowed = bool(found) and not self.show_all.isChecked()
            shown = found if narrowed else found + rest
            for unmarked, _, distance, name, photo in shown:
                item = QListWidgetItem(name)
                item.setData(Qt.ItemDataRole.UserRole, photo.path)
                self.photo_list.addItem(item)
                if same_point and photo.path == previous:
                    self.photo_list.setCurrentItem(item)
            if not self.photo_list.currentItem() and self.photo_list.count():
                self.photo_list.setCurrentRow(0)
            if narrowed:
                hint = f"{len(found)} photos should contain this point. ← → to step through."
            elif found:
                hint = f"All photos, with the {len(found)} likely ones first."
            elif self.state.project.photos:
                hint = "Can't tell which photos hold this point, so all are listed, nearest first."
        self.marking_hint.setText(hint)
        self.photo_list.blockSignals(False)
        self._annotate()
        self._show_photo()

    def _annotate(self) -> None:
        """Mark counts, readiness and questionable marks, without rebuilding anything."""
        project = self.state.project
        unit = project.crs.unit
        apart = self._predictor.disagreement(project)
        bad = {key: d for key, d in apart.items() if d * UNITS[unit] > DISAGREES} \
            if not project.crs.is_local else {}

        # After alignment each mark has a miss measured with the calibrated cameras, from the
        # marks as they are now. Without cameras, the calibration's own figures stand.
        measured = self._live_misses()
        limit = self._miss_limit(measured)
        photos = {p.path: p for p in project.photos}
        close = [p.name for p in project.points
                 if p.role != ROLE_OFF and automark.narrow(project, p, photos)]
        misses = {(name, path): miss for name, marks in measured.items()
                  for path, miss in marks.items()}
        bad.update({key: miss for key, miss in misses.items() if miss > limit})

        self.table.blockSignals(True)
        for row, p in enumerate(project.points):
            item = self.table.item(row, MARKS)
            if item is None:
                continue
            count = len(p.marks)
            wrong = [path for name, path in bad if name == p.name]
            item.setText(f"⚠ {count}" if wrong else str(count))
            color, tip = None, ""
            if p.role != ROLE_OFF:
                if wrong:
                    color, tip = BAD_COLOR, ("A mark disagrees with the others" if len(wrong) == 1
                                         else f"{len(wrong)} marks disagree with the others")
                elif p.name in close:
                    color, tip = FEW_COLOR, "Marked photos are close together; height is weak"
                elif count >= GOOD:
                    color, tip = GOOD_COLOR, "Well marked"
                elif count >= ENOUGH:
                    color, tip = ENOUGH_COLOR, f"Enough; {GOOD} is better"
                elif count:
                    color, tip = FEW_COLOR, f"Needs at least {ENOUGH} marks"
                else:
                    tip = "Not marked yet"
            item.setData(Qt.ItemDataRole.BackgroundRole, QColor(theme.tone(color)) if color else None)
            item.setToolTip(tip)
            own = measured.get(p.name)
            if (cell := self.table.item(row, MISS)) is not None and p.role != ROLE_OFF:
                cell.setText(f"{sum(own.values()) / len(own):.1f}" if own else "–")
        self.table.blockSignals(False)

        point = self.current_point()
        for i in range(self.photo_list.count() if point else 0):
            item = self.photo_list.item(i)
            path = item.data(Qt.ItemDataRole.UserRole)
            off = bad.get((point.name, path))
            tick = "  ✓ auto" if path in point.auto else "  ✓ marked"
            text = Path(path).name + (tick if path in point.marks else "")
            miss = misses.get((point.name, path))
            if miss is not None:
                text += f"  {'⚠ ' if off is not None else ''}{miss:,.1f} px off"
            elif off is not None:
                text += f"  ⚠ {off:,.1f} {unit} off"
            item.setText(text)
            item.setToolTip("" if off is None else "This mark disagrees with the others")
            item.setData(Qt.ItemDataRole.ForegroundRole, None if off is None else QColor(theme.tone(BAD_TEXT)))
        text = self._readiness(len(bad))
        if close:
            text += (f"  ⚠ Clicks close together on {', '.join(close[:4])}"
                     f"{' and more' if len(close) > 4 else ''}.")
        self.readiness.setText(text)
        self._show_accuracy()
        self._show_live(point is not None and point.name in close)

    def _show_live(self, close: bool) -> None:
        """This point's differences from the survey, updated with every click."""
        project, point = self.state.project, self.current_point()
        cams = self._cameras if point else {}
        manual = sum(k in cams for k in point.marks if k not in point.auto) if point else 0
        self.auto_button.setEnabled(manual >= 2)
        self.auto_button.setToolTip(
            "Find your marked spot in the other photos" if manual >= 2 else
            "Calibrate first, then mark 2 or more photos by hand")
        self.clear_auto_button.setEnabled(bool(point and (point.auto or point.compare)))
        self.clear_all_button.setEnabled(any(p.marks or p.compare for p in project.points))
        if not point:
            self.live.setText("")
            return
        now = automark.preview(project, point, cams) if cams else None
        if not cams:
            lines = ["Calibrate to see live differences."]
        elif now is None:
            lines = ["Mark 2 photos to see the differences."]
        else:
            d, parts = project.crs.decimals, []
            for i, title in enumerate(("East", "North", "Height")):
                text = f"{title} <b>{now[i]:+.{d}f}</b>"
                if self._was and f"{self._was[i]:+.{d}f}" != f"{now[i]:+.{d}f}":
                    text += f" (was {self._was[i]:+.{d}f})"
                parts.append(text)
            lines = [f"Off by, from {now[3]} marks ({project.crs.unit}): " + " &nbsp; ".join(parts)]
        if close:
            lines.append(f"<span style='color:{BAD_TEXT}'>⚠ These photos were taken close together, "
                         "so the height is weak. Mark one from farther away.</span>")
        self.live.setText("<br>".join(lines))

    def auto_mark(self) -> None:
        point = self.current_point()
        if point is None:
            return
        self._was = (automark.preview(self.state.project, point, self._cameras) or (None,))[:3]
        actions.auto_mark(self.state, self, point)

    def clear_auto(self) -> None:
        point = self.current_point()
        if point is None or not (point.auto or point.compare):
            return
        self._was = None
        used = len(point.auto)
        point.clear_auto()
        said = (f"Removed {used} auto-mark{'' if used == 1 else 's'} from {point.name}." if used else
                f"No auto-marks in use on {point.name}; only the comparison circles were cleared.")
        self.state.add_log(INFO, said)
        self.state.touch(self.state.points_changed)
        self.state.message.emit(said)

    def clear_all(self) -> None:
        points = self.state.project.points
        point = self.current_point()
        total = sum(len(p.marks) for p in points)
        box = QMessageBox(QMessageBox.Icon.Question, "Clear All Marks",
                          "Remove your marks and the automatic ones? This can't be undone. "
                          "Export Marks saves them first.", parent=self)
        one = None
        if point is not None and (point.marks or point.compare):
            one = box.addButton(f"Point {point.name} ({len(point.marks)})",
                                QMessageBox.ButtonRole.DestructiveRole)
        every = box.addButton(f"All Points ({total})", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Cancel))
        box.exec()
        if box.clickedButton() is every:
            chosen, where = points, "every point"
        elif one is not None and box.clickedButton() is one:
            chosen, where = [point], point.name
        else:
            return
        removed = sum(len(p.marks) for p in chosen)
        for p in chosen:
            p.marks, p.auto, p.compare = {}, [], {}
        self._was = None
        said = f"Removed {removed} photo mark{'' if removed == 1 else 's'} from {where}."
        self.state.add_log(INFO, said)
        self.state.touch(self.state.points_changed)
        self.state.message.emit(said)

    def export_marks(self) -> None:
        if not any(p.marks for p in self.state.project.points):
            QMessageBox.information(self, "Export Marks", "No point has a photo mark yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Marks", "marks.csv",
                                              "CSV (*.csv);;Text (*.txt)")
        if path:
            try:
                count = gcp.export_marks(self.state.project, path)
            except OSError as exc:
                QMessageBox.critical(self, "Export Marks", str(exc))
                return
            self.state.message.emit(f"Exported {count} photo marks to {Path(path).name}")

    def import_marks(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Marks", "",
                                              "Marks files (*.csv *.txt);;All files (*)")
        if not path:
            return
        try:
            added, left_out = gcp.import_marks(self.state.project, path)
        except (OSError, ValueError, csv.Error) as exc:
            QMessageBox.critical(self, "Import Marks", str(exc))
            return
        said = f"Imported {added} photo marks from {Path(path).name}."
        if left_out:
            said += " Left out: " + ", ".join(left_out) + "."
        self.state.add_log(INFO, said)
        if added:
            self.state.touch(self.state.points_changed)
        if left_out or not added:
            QMessageBox.information(self, "Import Marks", said)
        self.state.message.emit(said)

    def _readiness(self, bad: int) -> str:
        points = self.state.project.points
        if not points:
            return ""
        control = [p for p in points if p.role == ROLE_CONTROL]
        used = [p for p in points if p.role != ROLE_OFF]
        notes = []
        if bad:
            notes.append("⚠ 1 mark looks off; check it." if bad == 1 else
                         f"⚠ {bad} marks look off; check them.")
        if min(sum(p.uses_position for p in control), sum(p.uses_height for p in control)) < 3:
            notes.append("Use at least 3 control points." if len(control) < 3 else
                         "Use at least 3 control points for position and 3 for height.")
        if not any(p.role == ROLE_CHECK for p in points):
            notes.append("No check points, so the accuracy report can't test the result.")
        short = sum(len(p.marks) < ENOUGH for p in used)
        notes.append(f"{short} of {len(used)} points need more marks (at least {ENOUGH} each)."
                     if short else "Every point has enough marks.")
        return "  ".join(notes)

    def _photo(self, path: str):
        return next(p for p in self.state.project.photos if p.path == path)

    def _show_photo(self) -> None:
        point, item = self.current_point(), self.photo_list.currentItem()
        if not point or not item:
            self.marker.show_image(None)
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        self.marker.show_image(path, point.marks.get(path),
                               self._predictor.pixel(self._photo(path), point), point.name,
                               auto=path in point.auto)
        self._show_marks()

    def _show_marks(self) -> None:
        """The calculated and auto marks beside the user's own, keeping the zoom."""
        point, item = self.current_point(), self.photo_list.currentItem()
        if not point or not item:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        self.marker.set_marks(point.marks.get(path), path in point.auto, point.compare.get(path),
                              automark.calculated(self._cameras, point, path))

    def _step_photo(self, by: int) -> None:
        row = self.photo_list.currentRow() + by
        if 0 <= row < self.photo_list.count():
            self.photo_list.setCurrentRow(row)

    def _read_ahead(self, _path: str) -> None:
        item = self.photo_list.item(self.photo_list.currentRow() + 1)
        if item:
            self.marker.preload(item.data(Qt.ItemDataRole.UserRole))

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
        before = automark.preview(self.state.project, point, self._cameras)
        self._was = before[:3] if before else None
        point.set_mark(path, value)
        # The new mark sharpens the guess for the photos still to come.
        self._predictor = Predictor(self.state.project)
        self._annotate()
        self._show_marks()
        self.state.set_modified()
