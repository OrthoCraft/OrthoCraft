"""Processing: a side panel per step, a progress ring, and the workflow.

Processing runs in the background on a copy of the project, so the other pages
stay usable while it works. Stages without an implementation are shown but
disabled.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPen
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QScrollArea,
                               QStackedWidget, QVBoxLayout, QWidget)

from photogrammetry.core import detail, lenses, share
from photogrammetry.core import preflight, report
from photogrammetry.core.log import DONE, ERROR, INFO, WARNING, explain, memory_use, duration
from photogrammetry.core.options import (CalibrationOptions, DenseOptions, OrthoOptions,
                                         changed_since, dense_changed, ortho_changed)
from photogrammetry.core.project import ROLE_CHECK, ROLE_CONTROL
from photogrammetry.core.changes import DENSE_STALE, ORTHO_STALE, SPARSE_STALE, calibration_replaced, snapshot
from photogrammetry.pipeline import STAGES, Stage, align
from photogrammetry.pipeline.align import fingerprint, work_folder

from . import actions, theme
from .dense_options import DensePanel
from .ortho_options import OrthoPanel
from .splat_options import SplatPanel
from .calibration_options import CalibrationPanel
from .log_view import LogView
from .sparse_page import SparsePage
from .unlock_dialog import UnlockDialog
from .state import AppState
from .widgets import Card, OnOff, button, heading, muted, rule
from .workers import Cancelled, _Task

# Sidebar entries under Processing: (key, title). All but Outputs run a stage.
SECTIONS = tuple((s.key, s.title) for s in STAGES) + (("outputs", "Outputs"),)
PANEL_WIDTH = 390
PAGE_3D = 4
STAGE = {s.key: s for s in STAGES}
FLAGS = {True: ("Good", "good"), False: ("Review", "warn")}  # word, label tone



class Step(QWidget):
    """Numbered circle joined to its neighbours by a line; filled when done."""

    def __init__(self, number: int, last: bool):
        super().__init__()
        self.number, self.last, self.done, self.stale = number, last, False, False
        self.setFixedWidth(30)
        self.setMinimumHeight(62)

    def set_done(self, done: bool, stale: bool = False) -> None:
        self.done, self.stale = done, stale
        self.update()

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = self.width() / 2
        if not self.last:
            qp.setPen(QPen(QColor(theme.BORDER), 2))
            qp.drawLine(QPointF(x, 28), QPointF(x, self.height()))
        if self.number > 1:
            qp.drawLine(QPointF(x, 0), QPointF(x, 4))
        colour = "#d9952b" if self.stale else theme.STRONG
        qp.setPen(QPen(QColor(colour), 1.8))
        qp.setBrush(QColor(colour if self.done else theme.CARD))
        qp.drawEllipse(QPointF(x, 16), 11.5, 11.5)
        qp.setPen(QColor(theme.CARD if self.done else theme.STRONG))
        qp.drawText(self.rect().adjusted(0, 0, 0, 32 - self.height()),
                    Qt.AlignmentFlag.AlignCenter,
                    "!" if self.stale else "✓" if self.done else str(self.number))


class Ring(QWidget):
    """Donut that fills clockwise from the top."""

    def __init__(self):
        super().__init__()
        self.fraction = 0.0
        self.setFixedSize(200, 200)

    def set_fraction(self, fraction: float) -> None:
        self.fraction = min(max(fraction, 0.0), 1.0)
        self.update()

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(13, 13, -13, -13)
        pen = QPen(QColor(theme.tone("#c9d1ca")), 20)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        qp.setPen(pen)
        qp.drawEllipse(rect)
        pen.setColor(QColor(theme.STRONG))
        qp.setPen(pen)
        qp.drawArc(rect, 90 * 16, -round(self.fraction * 360 * 16))


class ProcessPage(QWidget):
    go_to = Signal(int)  # another page of the application
    report_requested = Signal()
    dense_report_requested = Signal()
    area_requested = Signal()
    fine_requested = Signal()
    progressed = Signal(object)  # percentage text while running, None when idle
    step_progress = Signal(float, str)
    step_ended = Signal(str, str, str)  # step, "done", "cancelled" or "failed", and why
    queue_requested = Signal()

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.section: str | None = None
        self._unlocked = False  # calibration settings, once there is a result
        self._before: tuple | None = None  # the settings as they were when unlocked
        self._task: _Task | None = None
        self._job, self._said, self._warned = "", "", False
        self._line = None  # the short log's line for the step now running
        self._stop = False
        self._quiet = False  # run by the queue: nobody is there to answer a message box
        self.queue_active = lambda: False
        self._started = 0.0
        self._fraction = 0.0
        self._expected: float | None = None  # seconds, from a comparable earlier run
        self._clock = QTimer(self, interval=1000)
        self._clock.timeout.connect(self._tick)
        whole = QVBoxLayout(self)
        whole.setContentsMargins(0, 0, 0, 0)
        self.views = QStackedWidget()
        whole.addWidget(self.views)
        first = QWidget()
        outer = self.row = QHBoxLayout(first)
        outer.setContentsMargins(0, 0, 0, 0)

        self.panel = self._build_panel()
        self.panel.setFixedWidth(0)
        self.panel.hide()
        self._slide = QVariantAnimation(self, duration=160)
        self._slide.valueChanged.connect(lambda w: self.panel.setFixedWidth(int(w)))
        self._slide.finished.connect(lambda: self.section or self.panel.hide())

        outer.addWidget(self.panel)
        outer.addWidget(self._build_progress(), 7)
        self.workflow = self._build_workflow()
        outer.addWidget(self.workflow, 10)
        outer.addStretch(1)
        self.views.addWidget(first)
        self.sparse = SparsePage(state)
        self.sparse.create.connect(lambda: self._from_sparse("sparse"))
        self.sparse.rematch.connect(lambda: self._from_sparse("rematch"))
        self.sparse.report.connect(self.report_requested.emit)
        self.views.addWidget(self.sparse)

        state.project_replaced.connect(self._lock)
        state.project_replaced.connect(self._note_inputs)
        for signal in (state.project_replaced, state.photos_changed, state.points_changed,
                       state.crs_changed, state.products_changed):
            signal.connect(self.refresh)
        self.refresh()

    def _note_inputs(self) -> None:
        """Older calibrations didn't record their marks; take them while they still match."""
        results = self.state.project.results
        if results.model and not results.used and results.inputs == fingerprint(self.state.project):
            results.used = snapshot(self.state.project)

    # Layout --------------------------------------------------------------

    def _build_panel(self) -> Card:
        panel = Card()
        self.panel_title = QLabel(alignment=Qt.AlignmentFlag.AlignHCenter)
        self.panel_title.setProperty("heading", True)
        self.panel_title.setWordWrap(True)
        self.panel_text = muted()
        self.panel_facts = QGridLayout()
        self.panel_facts.setVerticalSpacing(6)
        self.panel_facts.setColumnStretch(1, 1)
        self.panel_button = button("", self._panel_action, primary=True)
        inside = QWidget(objectName="plain")
        column = QVBoxLayout(inside)
        column.setContentsMargins(0, 0, 6, 0)
        column.addWidget(self.panel_text)
        self.locked_banner = QLabel("<b>\U0001f512 Calibration Locked</b><br>These settings made "
                                    "the current calibration.", wordWrap=True,
                                    objectName="locked")
        column.addWidget(self.locked_banner)
        self.options_panel = CalibrationPanel(self.state)
        column.addWidget(self.options_panel)
        self.dense_panel = DensePanel(self.state, self._fill_panel)
        self.dense_panel.report.connect(self.dense_report_requested.emit)
        self.dense_panel.draw_area.connect(self.area_requested.emit)
        self.dense_panel.show_fine.connect(self.fine_requested.emit)
        column.addWidget(self.dense_panel)
        self.splat_panel = SplatPanel(self.state, self._fill_panel)
        column.addWidget(self.splat_panel)
        self.ortho_panel = OrthoPanel(self.state, self._fill_panel)
        column.addWidget(self.ortho_panel)
        self.facts_title = QLabel("<b>Last Result</b>")
        column.addWidget(self.facts_title)
        self.notice = QLabel(wordWrap=True)
        self.notice.setProperty("tone", "warn")
        column.addWidget(self.notice)
        column.addLayout(self.panel_facts)
        self.preview_row = QWidget()
        line = QHBoxLayout(self.preview_row)
        line.setContentsMargins(0, 6, 0, 0)
        line.addWidget(muted("Generate Orthomosaic in Quality Report"), 1)
        self.preview_switch = OnOff()  # not locked: it doesn't affect the calibration
        self.preview_switch.setToolTip("Shows the orthomosaic in the quality report.")
        self.preview_switch.toggled.connect(self._set_preview)
        line.addWidget(self.preview_switch)
        column.addWidget(self.preview_row)
        self.report_button = button("View Quality Report", self.report_requested.emit)
        column.addWidget(self.report_button)
        self.camera_row = QWidget()
        line = QHBoxLayout(self.camera_row)
        line.setContentsMargins(0, 0, 0, 0)
        self.save_camera = button("Save Camera", self._save_camera)
        self.save_camera.setToolTip("Keeps this calibration's lens values on this computer. "
                                    "Later calibrations with this camera start from them.")
        line.addWidget(self.save_camera)
        self.share_camera = button("Share Camera", self._share_camera)
        self.share_camera.setToolTip("Opens a web form filled with the camera, lens values and "
                                     "error numbers. Nothing is sent until you submit it.")
        line.addWidget(self.share_camera)
        column.addWidget(self.camera_row)
        column.addStretch(1)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inside)
        scroll.viewport().setAutoFillBackground(False)
        inside.setAutoFillBackground(False)
        header = QHBoxLayout()
        gear = self.options_panel.gear
        balance = QWidget()  # keeps the title centred beside the gear
        balance.setFixedSize(gear.sizeHint().width(), 1)
        header.addWidget(balance)
        header.addWidget(self.panel_title, 1)
        header.addWidget(gear)
        panel.body.addLayout(header)
        panel.body.addWidget(scroll, 1)
        self.unlock_button = button("\U0001f513 Unlock Calibration", self._ask_unlock,
                                    primary=True)
        panel.body.addWidget(self.unlock_button)
        foot = QHBoxLayout()
        self.lock_button = button("\U0001f512 Cancel and Lock", self._cancel_unlock)
        foot.addWidget(self.lock_button)
        foot.addWidget(self.panel_button, 1)
        panel.body.addLayout(foot)
        return panel

    def _build_progress(self) -> Card:
        card = Card("Progress")
        card.setMinimumWidth(320)
        card.setMaximumWidth(520)
        card.body.addSpacing(24)
        self.ring = Ring()
        card.body.addWidget(self.ring, 0, Qt.AlignmentFlag.AlignHCenter)
        card.body.addSpacing(12)
        self.percent = QLabel(alignment=Qt.AlignmentFlag.AlignHCenter)
        self.percent.setStyleSheet("font-size: 32pt;")
        word = QLabel("Completed", alignment=Qt.AlignmentFlag.AlignHCenter)
        word.setStyleSheet("font-weight: 600; font-size: 12pt;")
        word.setProperty("tone", "strong")
        self.activity, self.timing = muted(), muted()
        card.body.addWidget(self.percent)
        card.body.addWidget(word)
        for label in (self.activity, self.timing):
            label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            card.body.addWidget(label)
        self.cancel_button = button("Cancel", self.cancel)
        self.cancel_button.setObjectName("danger")
        self.cancel_button.hide()
        card.body.addWidget(self.cancel_button)
        card.body.addSpacing(20)
        self._add_summary(card)
        card.body.addStretch(1)
        return card

    def _build_workflow(self) -> Card:
        workflow = Card("Workflow")
        workflow.setMaximumWidth(760)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(0)
        self.buttons, self.steps, self.badges = [], [], {}
        for row, stage in enumerate(STAGES):
            step = Step(row + 1, row == len(STAGES) - 1)
            self.steps.append(step)
            grid.addWidget(step, row, 0)
            text = QVBoxLayout()
            text.setContentsMargins(0, 6, 0, 0)
            text.setSpacing(2)
            title = QLabel(f"<b>{stage.title.replace('&', '&amp;')}</b>", wordWrap=True)
            head = QHBoxLayout()
            head.addWidget(title)
            badge = self.badges[stage.key] = QLabel("\u26a0 Not Current", objectName="stale")
            badge.hide()
            head.addWidget(badge)
            head.addStretch(1)
            text.addLayout(head)
            text.addWidget(muted(stage.detail))
            text.addStretch(1)
            grid.addLayout(text, row, 1)
            run = button("Run" if stage.run else "Not Built Yet",
                         lambda s=stage: self.run(s), primary=stage.run is not None)
            grid.addWidget(run, row, 2, Qt.AlignmentFlag.AlignTop)
            self.buttons.append((stage, run))
        workflow.body.addLayout(grid)
        self.queue_button = button("Overnight Queue", self.queue_requested.emit)
        workflow.body.addWidget(self.queue_button, 0, Qt.AlignmentFlag.AlignRight)
        self.running = QWidget()  # progress, where the ring isn't on screen
        line = QHBoxLayout(self.running)
        line.setContentsMargins(0, 6, 0, 0)
        self.running_text = muted()
        line.addWidget(self.running_text, 1)
        stop = button("Cancel", self.cancel)
        stop.setObjectName("danger")
        line.addWidget(stop)
        self.running.hide()
        workflow.body.addWidget(self.running)
        workflow.body.addSpacing(10)
        self.log_view = LogView(self.state)
        workflow.body.addWidget(self.log_view, 1)
        return workflow

    def _add_summary(self, card: Card) -> None:
        card.body.addWidget(heading("Project"), 0, Qt.AlignmentFlag.AlignHCenter)
        card.body.addWidget(rule())
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setVerticalSpacing(8)
        self.facts = {}
        for row, key in enumerate(("Photos in Use", "With GPS", "Control Points",
                                   "Check Points")):
            grid.addWidget(muted(key), row, 0)
            value = QLabel(alignment=Qt.AlignmentFlag.AlignRight)
            value.setStyleSheet("font-size: 13pt;")
            value.setProperty("tone", "strong")
            grid.addWidget(value, row, 1)
            self.facts[key] = value
        card.body.addLayout(grid)
        card.body.addWidget(muted("Coordinate System"))
        value = self.facts["Coordinate System"] = QLabel(wordWrap=True)
        value.setStyleSheet("font-weight: 600;")
        card.body.addWidget(value)

    # Locking -------------------------------------------------------------

    def _ask_unlock(self) -> None:
        if not self.busy and UnlockDialog(self).exec():
            self.unlock()
            self.state.add_log(INFO, "Calibration unlocked.")

    def unlock(self) -> None:
        """Let the settings change. Only marks the orthomosaic as out of date."""
        settings = self.state.project.settings
        self._before = (copy.deepcopy(settings.get("calibration")),
                        bool(settings.get(ORTHO_STALE)))
        self._unlocked = True
        if self._file(self.state.project.products.orthomosaic):
            settings[ORTHO_STALE] = True
            self.state.set_modified()
        self.refresh()

    def _cancel_unlock(self) -> None:
        """Put the old settings back and lock; the calibration never changed."""
        settings = self.state.project.settings
        if self._before is not None:
            calibration, stale = self._before
            if calibration is None:
                settings.pop("calibration", None)
            else:
                settings["calibration"] = calibration
            settings[ORTHO_STALE] = stale
            self.options_panel.load()
            self.state.set_modified()
        self._lock()
        self.state.add_log(INFO, "Calibration locked again. Settings were not changed.")
        self.refresh()

    def _lock(self) -> None:
        self._unlocked, self._before = False, None

    @property
    def _locked(self) -> bool:
        return self.state.project.results.model is not None and not self._unlocked

    def _show_lock(self) -> None:
        """Once calibrated, the settings only change after unlocking them."""
        calibrated = self.state.project.results.model is not None
        here = self.section == "align" and calibrated
        self.locked_banner.setVisible(here and not self._unlocked)
        self.unlock_button.setVisible(here and not self._unlocked)
        self.lock_button.setVisible(here and self._unlocked)
        self.panel_button.setVisible(not (here and not self._unlocked))
        self.options_panel.set_locked(self._locked)

    # Side panel ----------------------------------------------------------

    def show_section(self, key: str | None) -> None:
        """Open the side panel for a sidebar entry, or close it."""
        if key == "sparse":
            self._slide.stop()
            self.panel.hide()
            self.panel.setFixedWidth(0)
            self.section = key
            self.sparse.host(self.workflow)
            self.views.setCurrentWidget(self.sparse)
            self.refresh()
            return
        if self.section == "sparse":
            self.row.insertWidget(2, self.workflow, 10)
            self.views.setCurrentIndex(0)
            self.section = None
            self.running.hide()
        changed = (self.section is None) != (key is None)
        self.section = key
        if key:
            self._fill_panel()
        if changed:
            self._slide.stop()
            start = 0 if self.panel.isHidden() else self.panel.width()
            self.panel.setFixedWidth(start)
            self.panel.show()
            self._slide.setStartValue(start)
            self._slide.setEndValue(PANEL_WIDTH if key else 0)
            self._slide.start()

    def _set_preview(self, on: bool) -> None:
        self.options_panel._set("ortho_preview", on)
        if on:
            actions.ensure_preview(self.state, self)

    def _fill_panel(self) -> None:
        key, project = self.section, self.state.project
        results = project.results
        stage = next((s for s in STAGES if s.key == key), None)
        self.panel_title.setText(dict(SECTIONS)[key])
        self._show_lock()
        facts, action, enabled, text = [], "Not Built Yet", False, ""
        flags, notice = {}, ""
        if stage:
            text = stage.detail + "."
            if stage.run:
                action = "Run Again" if self._done(stage) else f"Run {stage.title}"
                enabled = self._can_run(stage)
        if key == "align" and results.model is not None:
            unit = project.crs.unit
            aligned = sum(c.calibrated for c in results.cameras)
            facts = [("Photos Aligned", f"{aligned} of {len(results.cameras)}"),
                     ("Tie Points", f"{results.tie_points:,}"),
                     ("Reprojection Error", f"{results.reprojection_px:.2f} px"),
                     ("Ground Sample Distance", f"{results.gsd:.3f} {unit}")]
            for role, title in ((ROLE_CONTROL, "Control RMS"), (ROLE_CHECK, "Check RMS")):
                rms = report.rms_3d(project, role)
                if rms is not None:
                    facts.append((title, f"{rms:.3f} {unit}"))
                    if role == ROLE_CONTROL:
                        flags[title] = rms <= 3 * results.gsd
            if results.intersections:
                facts.append(("Intersection Points", f"{results.intersections:,}"))
            if results.seconds:
                facts.append(("Run Time", duration(results.seconds)))
            checks = {c.title: c.status == report.PASS for c in report.quality_checks(project)}
            for fact, check in (("Photos Aligned", "Calibrated images"),
                                ("Reprojection Error", "Reprojection error"),
                                ("Check RMS", "Check points")):
                if check in checks:
                    flags[fact] = checks[check]
            need = changed_since(project)
            if need == "run":
                notice = "Settings changed since this result. Run Again to apply them."
            elif need == "optimize":
                notice = "Settings changed. Re-optimize or Run Again recommended."
            elif results.inputs != fingerprint(project):
                notice = "Points or marks changed. Re-optimize recommended."
        elif key == "dense" and self._done(stage) and dense_changed(project):
            notice = "Settings changed. Run Again to apply them."
        elif key == "ortho" and self._done(stage) and ortho_changed(project):
            notice = "Settings changed. Run Again to apply them."
        elif key == "splat":
            notice = "Training isn't built yet. Your choices are saved for it."
        elif key == "outputs":
            made = [(title, getattr(project.products, name)) for name, title in (
                ("point_cloud", "Point Cloud"), ("dense", "Dense Point Cloud"), ("mesh", "Mesh"), ("dsm", "Surface Model"),
                ("orthomosaic", "Orthomosaic"))]
            facts = [(title, Path(path).name) for title, path in made if self._file(path)]
            text = "Files made from this project." if facts else "Nothing has been made yet."
            action, enabled = "Open Folder", bool(facts)

        while self.panel_facts.count():
            widget = self.panel_facts.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for row, (name, value) in enumerate(facts):
            self.panel_facts.addWidget(muted(name), row, 0)
            number = QLabel(value, wordWrap=True, alignment=Qt.AlignmentFlag.AlignRight)
            number.setStyleSheet("font-weight: 600;")
            self.panel_facts.addWidget(number, row, 1)
            if name in flags:
                word, mood = FLAGS[flags[name]]
                flag = QLabel(word, alignment=Qt.AlignmentFlag.AlignRight)
                flag.setStyleSheet("font-weight: 600;")
                theme.set_tone(flag, mood)
                self.panel_facts.addWidget(flag, row, 2)
        # Calibration explains itself on hover; the others say it in the panel.
        self.panel_title.setToolTip(text if key == "align" else "")
        self.panel_text.setText(text)
        self.panel_text.setVisible(key != "align")
        self.options_panel.gear.setVisible(key == "align")
        self.options_panel.setVisible(key == "align")
        self.preview_row.setVisible(key == "align")
        self.dense_panel.setVisible(key == "dense")
        if key == "dense":
            self.dense_panel.load()
        self.ortho_panel.setVisible(key == "ortho")
        if key == "ortho":
            self.ortho_panel.load()
        self.splat_panel.setVisible(key == "splat")
        if key == "splat":
            self.splat_panel.load()
        self.preview_switch.blockSignals(True)
        self.preview_switch.setChecked(CalibrationOptions.of(project).ortho_preview)
        self.preview_switch.blockSignals(False)
        self.facts_title.setVisible(key == "align" and bool(facts))
        self.report_button.setVisible(key == "align" and bool(facts))
        self.camera_row.setVisible(key == "align" and bool(facts) and not results.simulated)
        self.share_camera.setVisible(bool(share.FORM))
        self.notice.setText(notice)
        self.notice.setVisible(bool(notice))
        self.panel_button.setText(action)
        self.panel_button.setEnabled(enabled)
        self._lock_settings()

    def _good_enough(self, title: str) -> bool:
        error = self.state.project.results.reprojection_px
        return error is None or error <= 1.5 or QMessageBox.question(
            self, title, f"This calibration's reprojection error is {error:.2f} px, which is "
            "high. Use its lens values anyway?") == QMessageBox.StandardButton.Yes

    def _save_camera(self) -> None:
        found = lenses.solved(self.state.project)
        if not found:
            QMessageBox.information(self, "Save Camera", "The photos don't record the camera "
                                    "and focal length, so there is nothing to save it under.")
            return
        if not self._good_enough("Save Camera"):
            return
        try:
            lenses.save([row for _, _, row in found])
        except OSError as exc:
            QMessageBox.warning(self, "Save Camera", f"The camera could not be saved: {exc}")
            return
        names = ", ".join(sorted({row["camera"] for _, _, row in found}))
        self.state.message.emit(f"Saved {names}. New calibrations start from these values.")

    def _share_camera(self) -> None:
        found = share.values(self.state.project)
        if not found:
            QMessageBox.information(self, "Share Camera", "This calibration has no lens values "
                                    "of its own to share.")
            return
        if not self._good_enough("Share Camera"):
            return
        for camera in found:  # one form for each lens
            box = QMessageBox(QMessageBox.Icon.Question, "Share Camera",
                              "A web form will open filled with exactly this. Nothing is sent "
                              "until you press Submit there.", parent=self)
            box.setInformativeText(share.text(camera))
            opening = box.addButton("Open Form", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is not opening:
                return
            QDesktopServices.openUrl(QUrl(share.link(camera), QUrl.ParsingMode.StrictMode))

    @staticmethod
    def _file(path: str) -> bool:
        return bool(path) and Path(path).exists()

    def _panel_action(self) -> None:
        stage = next((s for s in STAGES if s.key == self.section), None)
        if stage and stage.run:
            self.run(stage)
        elif self.section == "outputs":
            products = self.state.project.products
            made = [p for p in (products.orthomosaic, products.dsm, products.mesh,
                                products.dense, products.point_cloud) if self._file(p)]
            if made:
                os.startfile(Path(made[0]).parent)

    def _from_sparse(self, what: str) -> None:
        """A button on the Sparse Point Cloud page. The workflow comes back to show the log."""
        if self.busy or not self.sparse.show_workflow():
            return
        if what == "sparse":
            self.run(STAGE["sparse"])
        else:
            self.run(Stage("align", "Re-match and Re-optimize", "", align.rematch))

    # State ---------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self._task is not None

    def _can_run(self, stage: Stage) -> bool:
        if stage.key in ("ortho", "sparse", "dense") and self.state.project.results.model is None:
            return False  # it is made from a calibration
        return not self.busy and sum(x.enabled for x in self.state.project.photos) >= 3

    def made(self, stage: Stage) -> bool:
        """Whether a step's result exists, current or not."""
        return self._done(stage)

    def _done(self, stage: Stage) -> bool:
        project = self.state.project
        if stage.key == "align":
            return project.results.model is not None
        product = {"mesh": project.products.mesh, "ortho": project.products.orthomosaic,
                   "sparse": project.products.sparse, "dense": project.products.dense}
        return self._file(product.get(stage.key, ""))

    def refresh(self) -> None:
        p = self.state.project
        used = [x for x in p.photos if x.enabled]
        for key, value in (("Photos in Use", len(used)),
                           ("With GPS", sum(x.geolocated for x in used)),
                           ("Control Points", sum(x.role == ROLE_CONTROL for x in p.points)),
                           ("Check Points", sum(x.role == ROLE_CHECK for x in p.points)),
                           ("Coordinate System", p.crs.name)):
            self.facts[key].setText(str(value))
        for stage, run in self.buttons:
            run.setEnabled(stage.run is not None and self._can_run(stage))
        for (stage, run), step in zip(self.buttons, self.steps):
            key = {"ortho": ORTHO_STALE, "sparse": SPARSE_STALE, "dense": DENSE_STALE}.get(stage.key)
            stale = bool(key and p.settings.get(key)) and self._done(stage)
            step.set_done(self._done(stage), stale)
            self.badges[stage.key].setVisible(stale)
            if stage.run:
                run.setText("Run Again" if step.done else "Run")
            if stage.key == "align" and self._locked and not self.busy:
                run.setText("\U0001f512 Locked")
                run.setEnabled(False)
        calibrated = p.results.model is not None
        self.queue_button.setEnabled(self.queue_active() or (calibrated and not self.busy))
        self.queue_button.setText("Show Overnight Queue" if self.queue_active() else
                                  "Overnight Queue")
        self.queue_button.setToolTip("Runs the sparse cloud, dense cloud and orthomosaic one after "
                                     "another." if calibrated else "Calibrate the project first.")
        if not self.busy:
            # steps not built yet are left out of the count
            built = [step for (stage, _), step in zip(self.buttons, self.steps) if stage.run]
            done = sum(step.done for step in built)
            self._show_progress(done / len(built),
                                f"{done} of {len(built)} steps done" if done else "Not started")
        if self.section == "sparse":
            self.sparse.refresh()
        elif self.section:
            self._fill_panel()
        self.running.setVisible(self.busy and self.section == "sparse")
        self._lock_settings()

    def _lock_settings(self) -> None:
        """While a step runs, no setting can change."""
        free = not self.busy
        for widget in (self.options_panel, self.options_panel.gear, self.splat_panel,
                       self.ortho_panel, self.preview_switch, self.unlock_button,
                       self.lock_button):
            widget.setEnabled(free)
        # The dense panel keeps its report and its Fine Detail link: they only show things.
        for child in self.dense_panel.findChildren(
                QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly):
            if child not in (self.dense_panel.view_report, self.dense_panel.fine):
                child.setEnabled(free)

    def _show_progress(self, fraction: float, activity: str) -> None:
        self.ring.set_fraction(fraction)
        self.percent.setText(f"{int(fraction * 100 + 1e-6)}%")
        self.activity.setText(activity)

    # Running -------------------------------------------------------------

    def run(self, stage: Stage, queued: dict | None = None) -> bool:
        """Start a step. queued: the settings the overnight queue holds. True if it started."""
        if self.busy or (queued is not None and (self.state.path is None
                                                 or not self._can_run(stage))):
            return False
        self._quiet = queued is not None
        if self.state.path is None:
            QMessageBox.information(self, stage.title, "Save the project first.")
            return False
        source = self.state.project
        full = stage.run is align.run
        problems = preflight.warnings(source) if full else []
        if not self._confirm(problems):
            return False
        self.state.save_now.emit()  # nothing is autosaved while the step runs
        used = sum(x.enabled for x in source.photos)
        detail = f" {used} photos."
        if full:
            scale = CalibrationOptions.of(source).image_scale
            name = {2: "2", 1: "1", 0.5: "1/2", 0.25: "1/4", 0.125: "1/8"}.get(scale, f"{scale:g}")
            detail = f" {used} photos, Image Scale {name}."
        self.state.add_log(INFO, f"{stage.title} started.{detail}", opens=stage.title)
        for problem in problems:
            self.state.add_log(WARNING, problem)
        self._said, self._warned, self._detail = "", False, ""
        self._line = None
        folder = work_folder(self.state.path)
        self._expected = self._comparable_time() if full else None
        self._started, self._fraction = time.monotonic(), 0.0
        self._clock.start()
        snapshot = copy.deepcopy(source)  # edits made meanwhile don't disturb the run
        for name, value in (queued or {}).items():
            if value is None:
                snapshot.settings.pop(name, None)
            else:
                snapshot.settings[name] = copy.deepcopy(value)
        self._stop = False

        def work(progress):
            def report(fraction, message):
                if self._stop:
                    raise Cancelled
                progress(fraction, message)

            return stage.run(snapshot, folder, report)

        task = self._task = _Task(work)
        self._job = stage.title
        task.progress.connect(lambda f, m: self._progress(stage, f, m))
        task.finished.connect(lambda: self._finished(stage, task, source, snapshot))
        self.state.processing = True
        if stage.key == "ortho":
            self.state.rewriting = True
            self.state.release_files.emit()
        self.cancel_button.setText("Cancel")
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.refresh()
        self._progress(stage, 0.0, "Starting")
        task.start()
        return True

    def _confirm(self, problems: list[str]) -> bool:
        if not problems:
            return True
        box = QMessageBox(QMessageBox.Icon.Warning, "Before Calibration",
                          "\n\n".join("• " + p for p in problems), parent=self)
        anyway = box.addButton("Run Anyway", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Go Back", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is anyway

    def _comparable_time(self) -> float | None:
        """How long the last run took, if it used the same photos and settings."""
        results = self.state.project.results
        same = sum(x.enabled for x in self.state.project.photos) == len(results.cameras)
        return results.seconds if same and changed_since(self.state.project) != "run" else None

    def _tick(self) -> None:
        if not self.busy:
            return
        spent = time.monotonic() - self._started
        memory = memory_use()
        if memory and memory[0] > 0.92 * memory[1] and not self._warned:
            self._warned = True
            self.state.add_log(WARNING, f"Memory is almost full. {memory[0]:.1f} of "
                                        f"{memory[1]:.0f} GB of RAM in use.")
        left = None
        if self._expected:
            left = max(self._expected - spent, 0)
        elif self._fraction > 0.1:
            left = spent * (1 - self._fraction) / self._fraction
        text = f"Elapsed {duration(spent)}"
        if left is not None and left > 30:
            text += f"<br>About {math.ceil(left / 60)} min left"
        self.timing.setText(text)

    def cancel(self, wait: bool = False) -> None:
        if not self.busy:
            return
        self._stop = True
        self.cancel_button.setText("Stopping…")
        self.cancel_button.setEnabled(False)
        if wait:
            task = self._task
            task.wait()
            self._finished(None, task, None, None)

    def _progress(self, stage: Stage, fraction: float, message: str) -> None:
        if not self.busy:
            return
        self._fraction = fraction
        step = re.sub(r"[\d,]+( of [\d,]+)?", "#", message)  # one line per step, not per photo
        if step != self._said and message != "Starting":
            self._close_line()
            self._said = step
            self.state.add_log(INFO, message.rstrip(".") + ".")
            self._line = self.state.log.entries[-1]
            self._step_began = self._shown = time.monotonic()
        else:
            if message != self._detail:  # every count goes to the detailed log
                detail.write(self.state.detail_log, [(INFO, message)])
            if step == self._said:
                self._update_line(message)
        self._detail = message
        self._show_progress(fraction, f"<b>{stage.title}</b><br>{message}")
        self.running_text.setText(f"{int(fraction * 100)}%  {message}")
        self._tick()
        self.progressed.emit(f"{int(fraction * 100)}%")
        self.step_progress.emit(fraction, message)

    def _line_text(self, message: str, tail: str) -> str:
        spent = time.monotonic() - self._step_began
        text = message.rstrip(".") + "."
        if spent >= 60:
            text += f" {duration(spent)} {tail}."
        return text

    def _close_line(self) -> None:
        """The step is over: leave its line with the last count and how long it took."""
        if self._line is not None:
            self.state.update_log(self._line, self._line_text(self._detail, "in this step"))
            self._line = None

    def _update_line(self, message: str) -> None:
        """Keep the step's line in the short log current: its count, and how long it has run."""
        now = time.monotonic()
        if self._line is None:
            return
        text = self._line_text(message, "so far")
        if text != self._line.message and now - self._shown >= 1:
            self._shown = now
            self.state.update_log(self._line, text)

    def _finished(self, stage, task: _Task, source, snapshot) -> None:
        if task is not self._task:
            return
        task.wait()
        self._task = None
        self.state.processing = False
        if self.state.rewriting:  # show the files again, however the run ended
            self.state.rewriting = False
            self.state.products_changed.emit()
        self.cancel_button.hide()
        self._close_line()
        job = self._job
        took = duration(time.monotonic() - self._started)
        self._clock.stop()
        self.timing.setText("")
        self.progressed.emit(None)
        project = self.state.project
        outcome, why, quiet = "failed", "The result was not kept.", self._quiet
        self._quiet = False
        if stage is None or isinstance(task.error and task.error[0], Cancelled):
            outcome, why = "cancelled", ""
            self.state.add_log(INFO, f"{job} was cancelled.", closes=job)
        elif task.error:
            why = explain(job, *task.error)
            self.state.add_log(ERROR, why, closes=job)
        if stage is not None and project is source and task.result is not None:
            if project.crs != snapshot.crs:
                self.state.add_log(WARNING, f"{job} result was not kept: the coordinate system "
                                            "changed while it was running.", closes=job)
                why = "The coordinate system changed while it was running."
                if not quiet:
                    QMessageBox.warning(self, stage.title, "The coordinate system changed while this "
                                        "was running, so the result was not kept. Run it again.")
            else:
                products, results = task.result
                made = {"align": ("point_cloud", "confidence_cloud", "preview", "sparse"), "sparse": ("sparse",), "dense": ("dense",),
                        "ortho": ("orthomosaic", "dsm", "sparse_dsm", "overlap")}[stage.key]
                if stage.key == "align":
                    project.results = results
                    self._lock()
                for name in made:  # later stages only add files
                    setattr(project.products, name, getattr(products, name))
                if stage.key == "align":
                    calibration_replaced(project, None if stage.run is align.run else
                                         time.monotonic() - self._started)
                elif stage.key == "sparse":
                    project.settings.pop(SPARSE_STALE, None)
                elif stage.key == "dense":
                    project.settings.pop(DENSE_STALE, None)
                    project.settings["dense_used"] = asdict(DenseOptions.of(snapshot))
                    project.settings["dense_run"] = {
                        "seconds": time.monotonic() - self._started,
                        "finished": datetime.now().isoformat(timespec="seconds")}
                    if self._file(project.products.orthomosaic):  # it can use the new surface
                        project.settings[ORTHO_STALE] = True
                elif not self._unlocked:
                    project.settings.pop(ORTHO_STALE, None)
                if stage.key == "ortho":
                    project.settings["ortho_used"] = asdict(OrthoOptions.of(snapshot))
                self.state.message.emit(f"{stage.title} finished")
                aligned = ""
                if stage.key == "align":
                    aligned = (f" {sum(c.calibrated for c in results.cameras)} of "
                               f"{len(results.cameras)} photos aligned.")
                self.state.add_log(DONE, f"{job} finished in {took}.{aligned}", closes=job)
                missed = snapshot.settings.get("fine_missed") if stage.key == "dense" else None
                if missed:
                    said = (f"No fine detail was found in {', '.join(missed)}. The points "
                            "there are as measured without Fine Detail.")
                    self.state.add_log(WARNING, said)
                    if not quiet:
                        QMessageBox.warning(self, "Fine Detail", said)
                if stage.run is align.run:
                    self.state.add_log(INFO, "Calibration locked.")
                    for text in report.suspects(project):
                        self.state.add_log(WARNING, text)
                self.state.touch(self.state.products_changed)
                outcome, why = "done", ""
        if stage is not None and stage.key == "ortho" and task.result is None:
            self.state.products_changed.emit()  # show the previous one again
        self.refresh()
        if (stage is not None and task.error and not quiet
                and not isinstance(task.error[0], Cancelled)):
            exc, detail = task.error
            box = QMessageBox(QMessageBox.Icon.Critical, stage.title,
                              str(exc) or type(exc).__name__, parent=self)
            box.setDetailedText(detail)
            box.exec()
        self.step_ended.emit(stage.key if stage else "", outcome, why)
