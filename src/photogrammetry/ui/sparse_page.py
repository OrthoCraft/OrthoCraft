"""Sparse Point Cloud: settings on the left, the 3D view, and the workflow or a point."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QKeySequence, QShortcut
from PySide6.QtWidgets import (QSplitter, QSplitterHandle, QAbstractItemView, QComboBox, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from photogrammetry.core import report
from photogrammetry.core.changes import (REOPTIMIZED, SPARSE_STALE, changed_points)
from photogrammetry.core.log import Entry
from photogrammetry.core.project import ROLE_CHECK, ROLE_CONTROL, ROLE_OFF
from photogrammetry.pipeline import align, automark
from photogrammetry.pipeline.align import fingerprint

from .point_card import PointCard
from .new_project_dialog import settings
from .state import AppState
from .widgets import Card, OnOff, button, chip, heading, muted, rule

SHOW = (("points", "Points"), ("cameras", "Cameras"), ("lines", "Camera Lines to Points"),
        ("control", "Control Points"))


def _rows(grid: QGridLayout, facts: list) -> None:
    while grid.count():
        widget = grid.takeAt(0).widget()
        widget.hide()
        widget.deleteLater()
    for row, (name, value) in enumerate(facts):
        grid.addWidget(muted(name), row, 0)
        label = QLabel(value, alignment=Qt.AlignmentFlag.AlignRight)
        label.setStyleSheet("font-weight: 600;")
        grid.addWidget(label, row, 1)


NARROWEST, START = 372, 560  # the right panel


class _Handle(QSplitterHandle):
    """The gap to drag. Double-click goes back to the starting width."""

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self.setToolTip("Drag to resize. Double-click for the starting width.")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self._dragging = False

    def paintEvent(self, event):
        lit = self._dragging or self.underMouse()
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.setPen(Qt.PenStyle.NoPen)
        qp.setBrush(QColor("#2f7fe0" if lit else "#bcd9c1"))
        qp.drawRoundedRect(QRectF(self.width() / 2 - 2.5, self.height() / 2 - 35, 5, 70), 2.5, 2.5)

    def mousePressEvent(self, event):
        self._dragging = True
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        self._dragging = False
        self.update()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.splitter().reset.emit()


class _Splitter(QSplitter):
    reset = Signal()

    def createHandle(self):
        return _Handle(self.orientation(), self)


class SparsePage(QWidget):
    create = Signal()
    rematch = Signal()
    report = Signal()

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.view = None  # made when first shown: it needs the graphics card
        self._loaded: tuple | None = None  # what the view is showing
        self._tried = None  # the calibration a missing cloud was last made for
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.left = self._build_left()
        row.addWidget(self.left)

        viewer = Card()
        head = QHBoxLayout()
        head.addStretch(1)
        head.addWidget(heading("3D Viewer"))
        head.addStretch(1)
        self.exaggerate = chip("Exaggerate Errors \u00d750")
        self.exaggerate.setAutoExclusive(False)
        self.exaggerate.setToolTip("Moves each green computed pin 50 times as far from its "
                                   "surveyed pin, so the direction of the error shows.")
        self.exaggerate.toggled.connect(lambda on: self.view and self.view.set_exaggerate(on))
        head.addWidget(self.exaggerate)
        head.addWidget(button("Top View", lambda: self.view and self.view.top()))
        head.addWidget(button("Front", lambda: self.view and self.view.controls.view("front")))
        head.addWidget(button("Side", lambda: self.view and self.view.controls.view("side")))
        head.addWidget(button("Fit", lambda: self.view and self.view.fit()))
        viewer.body.addLayout(head)
        viewer.body.addWidget(rule())
        self.viewer_body = QVBoxLayout()
        viewer.body.addLayout(self.viewer_body, 1)
        viewer.body.addWidget(muted("Drag to move. Scroll to zoom. Press the wheel and drag to rotate. "
                                    "Double-click to center. Click a point for its photos."))
        self.split = _Splitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(12)
        self.split.addWidget(viewer)
        self.split.setStretchFactor(0, 1)
        self.split.splitterMoved.connect(self._dragged)
        self.split.reset.connect(self._reset_width)
        row.addWidget(self.split, 1)
        self._wanted = settings().value("sparse_right_width", 0, int)  # 0: the starting width

        self.right = QStackedWidget()
        self.home = QWidget()  # the workflow card is moved in here
        QVBoxLayout(self.home).setContentsMargins(0, 0, 0, 0)
        self.card = PointCard(state)
        self.card.closed.connect(self._show_workflow)
        self.right.addWidget(self.home)
        self.right.addWidget(self.card)
        self.split.addWidget(self.right)
        self.split.setStretchFactor(1, 0)

        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        escape.activated.connect(lambda: self.right.currentWidget() is self.card
                                 and self.card.request_close())
        for signal in (state.points_changed, state.products_changed):
            signal.connect(self.refresh)
        state.project_replaced.connect(self._replaced)

    def _build_left(self) -> Card:
        card = Card()
        title = QHBoxLayout()
        title.addStretch(1)
        title.addWidget(heading("Sparse Point Cloud"))
        self.stale = QLabel("\u26a0 Not Current", objectName="stale")
        title.addWidget(self.stale)
        title.addStretch(1)
        card.body.addLayout(title)
        card.body.addWidget(rule())
        card.body.addWidget(muted("Shows the calibration tie points in 3D, with the cameras and "
                                  "your control."))
        card.body.addWidget(QLabel("<b>Show</b>"))
        self.switches = {}
        for key, text in SHOW:
            line = QHBoxLayout()
            line.addWidget(QLabel(text), 1)
            switch = self.switches[key] = OnOff()
            switch.setChecked(True)
            switch.flip_on_any_click()
            switch.toggled.connect(lambda on, k=key: self.view and self.view.set_shown(k, on))
            line.addWidget(switch)
            card.body.addLayout(line)
        line = QHBoxLayout()
        line.addWidget(muted("Point Size"))
        self.sizes = QComboBox()
        self.sizes.addItems([str(i) for i in range(1, 8)])
        self.sizes.setCurrentText("3")
        self.sizes.currentTextChanged.connect(lambda t: self.view and self.view.set_size(int(t)))
        line.addWidget(self.sizes)
        line.addStretch(1)
        card.body.addLayout(line)

        card.body.addWidget(QLabel("<b>Last Result</b>"))
        self.facts = QGridLayout()
        self.facts.setColumnStretch(1, 1)
        card.body.addLayout(self.facts)
        self.calibration = QWidget()
        inner = QVBoxLayout(self.calibration)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addWidget(QLabel("<b>Calibration Result</b>"))
        self.calibration_facts = QGridLayout()
        self.calibration_facts.setColumnStretch(1, 1)
        inner.addLayout(self.calibration_facts)
        inner.addWidget(button("View Quality Report", self.report.emit))
        card.body.addWidget(self.calibration)
        self.again = button("Create Sparse Cloud Again", self.create.emit)
        self.again.setToolTip("Makes the sparse cloud again from the calibration, as Run Again "
                              "in the workflow does.")
        card.body.addWidget(self.again)

        self.changes = QFrame(objectName="changes")
        inner = QVBoxLayout(self.changes)
        self.changes_title = QLabel(wordWrap=True)
        inner.addWidget(self.changes_title)
        inner.addWidget(QLabel("The calibration doesn't use these marks yet.", wordWrap=True))
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(("Point", "My Marks", "Auto-Marks"))
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.cellClicked.connect(
            lambda r, _: self.open_point(self.table.item(r, 0).text()))
        inner.addWidget(self.table, 1)
        inner.addStretch(0)  # keeps the words at the top when there is no list
        self.changes.setMinimumHeight(130)
        card.body.addWidget(self.changes, 1)
        self.spacer = QWidget()
        card.body.addWidget(self.spacer, 1)
        self.rematch_button = button("Re-match and Re-optimize Calibration", self.rematch.emit)
        self.rematch_button.setObjectName("blue")
        card.body.addWidget(self.rematch_button)
        return card

    def resizeEvent(self, event):
        super().resizeEvent(event)
        wide = self.width()
        self.left.setFixedWidth(min(max(int(wide * 0.23), 290), 390))
        self._fit_right()
        gap = "\n" if self.left.width() < 340 else " "
        self.rematch_button.setText(f"Re-match and Re-optimize{gap}Calibration")

    def _starting_width(self) -> int:
        return min(max(int(self.width() * 0.34), NARROWEST), START)

    def _fit_right(self) -> None:
        widest = max(self.width() // 2, NARROWEST)
        self.right.setMinimumWidth(NARROWEST)
        self.right.setMaximumWidth(widest)
        right = min(max(self._wanted or self._starting_width(), NARROWEST), widest)
        room = self.split.width() - self.split.handleWidth()
        if room > right:
            self.split.setSizes([room - right, right])

    def _dragged(self, *_) -> None:
        self._wanted = self.right.width()
        settings().setValue("sparse_right_width", self._wanted)

    def _reset_width(self) -> None:
        self._wanted = 0
        settings().remove("sparse_right_width")
        self._fit_right()

    # The workflow card -----------------------------------------------------

    def host(self, workflow: QWidget) -> None:
        self.home.layout().addWidget(workflow)

    def _show_workflow(self) -> None:
        self.right.setCurrentWidget(self.home)
        self.table.clearSelection()
        if self.view:
            self.view.select(None)

    def show_workflow(self) -> bool:
        """Back to the workflow; False when an unsaved mark keeps the point card."""
        if self.right.currentWidget() is self.card:
            return self.card.request_close()
        return True

    def open_point(self, name: str) -> None:
        if not any(p.name == name for p in self.state.project.points):
            return
        if not self.card.show_point(name):
            return
        self.right.setCurrentWidget(self.card)
        if self.view:
            self.view.select(name)

    # Contents ---------------------------------------------------------------

    def _replaced(self) -> None:
        self.card.clear()
        self._show_workflow()
        self._loaded = None
        self.refresh()

    def _make_cloud(self) -> None:
        """For projects calibrated before the cloud came with calibration. Tried once each."""
        results = self.state.project.results
        if results is self._tried or not self.state.path:
            return
        if (align.work_folder(self.state.path) / "model.npz").exists():
            self._tried = results
            QTimer.singleShot(0, self.create.emit)

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_right()
        self.refresh()

    def refresh(self) -> None:
        if not self.isVisible():
            return
        project, results = self.state.project, self.state.project.results
        path = project.products.sparse
        made = bool(path) and Path(path).exists()
        calibrated = results.model is not None
        current = not calibrated or results.inputs == fingerprint(project)
        busy = self.state.processing
        self.stale.setVisible(made and bool(project.settings.get(SPARSE_STALE)))
        self.rematch_button.setVisible(not current)
        self.rematch_button.setEnabled(not busy)
        self.again.setEnabled(calibrated and not busy)
        outdated = not made or bool(project.settings.get(SPARSE_STALE))
        if calibrated and not results.simulated and outdated and not busy:
            self._make_cloud()
        self._fill_changes(current)
        self._load(path if made else "")

        reoptimized = project.settings.get(REOPTIMIZED)
        show = calibrated and current and reoptimized is not None
        self.calibration.setVisible(show)
        if show:
            facts = [("Reprojection Error", f"{results.reprojection_px:.2f} px")]
            for role, title in ((ROLE_CONTROL, "Control RMS"), (ROLE_CHECK, "Check RMS")):
                rms = report.rms_3d(project, role)
                if rms is not None:
                    facts.append((title, f"{rms:.3f} {project.crs.unit}"))
            facts.append(("Run Time", f"{int(reoptimized) // 60} min {int(reoptimized) % 60:02d} s"))
            _rows(self.calibration_facts, facts)

    def _fill_changes(self, current: bool) -> None:
        self.changes.setVisible(not current)
        self.spacer.setVisible(current)
        if current:
            return
        rows = changed_points(self.state.project)
        count = f" on {len(rows)} Point{'s' if len(rows) != 1 else ''}" if rows else ""
        self.changes_title.setText(f"<b>\u26a0 Marks Changed{count}</b>")
        self.table.setVisible(bool(rows))
        self.table.setRowCount(len(rows))
        for r, (name, mine, auto) in enumerate(rows):
            for c, value in enumerate((name, mine or "–", auto or "–")):
                self.table.setItem(r, c, QTableWidgetItem(str(value)))
            if name == self.card.name:
                self.table.selectRow(r)

    def _load(self, path: str) -> None:
        """Bring the 3D view up to date, reading the cloud only when it is new."""
        project = self.state.project
        if self.view is None:
            from .sparse_view import SparseView
            self.view = SparseView()
            self.view.point_clicked.connect(self.open_point)
            self.viewer_body.addWidget(self.view)
        cloud_key = (path, Path(path).stat().st_mtime_ns if path else 0)
        cams = automark.cameras(project) if path else {}
        new = self._loaded is None or self._loaded[0] != cloud_key
        poses = hash(tuple(tuple(np.round(c, 2)) for _, c, _ in cams.values()))
        entries = []
        made = count = None
        if path:
            origin = np.array(project.results.model["origin"])
            if new:
                with np.load(path) as data:
                    shift = data["origin"] - origin
                    self.view.set_cloud(data["xyz"] + shift.astype(np.float32), data["rgb"])
                    self._count, self._made = len(data["xyz"]), str(data["made"])
            count, made = self._count, self._made
            for p in project.points:
                marked = [cams[k][1] for k in p.marks if k in cams]
                found = project.results.points.get(p.name) if p.role != ROLE_OFF else None
                entries.append((p.name, p.role, np.array([p.e, p.n, p.z]) - origin,
                                marked if p.role != ROLE_OFF else [],
                                None if found is None else np.array(found.computed) - origin))
        elif new:
            self.view.set_cloud(None, None)
        if new or self._loaded[1] != poses:
            self.view.set_cameras([(R, C) for R, C, _ in cams.values()])
        self.view.set_points(entries, project.crs.unit)
        self.view.set_exaggerate(self.exaggerate.isChecked())
        self.view.set_note("" if path else "No sparse point cloud yet." if project.results.model
                           else "Run Calibration first.")
        if new and path:
            self.view.fit()
        self._loaded = cloud_key, poses
        facts = []
        if path:
            when = Entry(made, "", "")
            facts = [("Points", f"{count:,}"), ("Cameras", f"{len(cams):,}"),
                     ("Control Points", str(sum(p.role == ROLE_CONTROL for p in project.points))),
                     ("Created", f"{when.date}   {when.time}")]
        _rows(self.facts, facts or [("", "Nothing made yet")])

    def shutdown(self) -> None:
        self.card.clear()
        if self.view:
            self.view.shutdown()
