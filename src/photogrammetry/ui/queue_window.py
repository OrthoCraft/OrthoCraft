"""The overnight queue: sparse cloud, dense cloud and orthomosaic of the open project, in a row.

Calibration is never part of it. The steps run through the Processing page, one at a time,
with the settings its panels held when the queue was started.
"""

from __future__ import annotations

import copy
import time
from datetime import datetime, timedelta

from PySide6.QtCore import Qt, QTime, QTimer, Signal
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QTimeEdit,
                               QVBoxLayout, QWidget)

from photogrammetry.core import power
from photogrammetry.core.changes import DENSE_STALE, ORTHO_STALE, SPARSE_STALE, changed_points
from photogrammetry.core.log import DONE, ERROR, INFO, WARNING, duration
from photogrammetry.core.options import (DENSITIES, ENGINES, SMOOTHING, DenseOptions, OrthoOptions,
                                         dense_changed, ortho_changed)
from photogrammetry.pipeline import STAGES

from . import theme
from .new_project_dialog import settings
from .state import AppState
from .widgets import ChipRow, OnOff, button, muted

JOB = "Overnight Queue"
STEPS = tuple(s for s in STAGES if s.key in ("sparse", "dense", "ortho"))
STALE = {"sparse": SPARSE_STALE, "dense": DENSE_STALE, "ortho": ORTHO_STALE}
LOCKED = ("dense", "dense_detail", "ortho")  # project settings held as they were at the start
COUNTDOWN = 60  # seconds to call off Sleep or Shut Down
AFTER = (("Leave PC On", "on"), ("Sleep", "sleep"), ("Shut Down", "off"))
SETUP, WAITING, RUNNING, ENDED = "setup", "waiting", "running", "ended"
PILLS = {"waiting": ("Waiting", "#eceeec", "#4d5a51"), "running": ("Running", "#cfe3fb", "#1c4f91"),
         "done": ("✓ Done", "#d7f0d9", "#0d5c1c"), "failed": ("✕ Failed", "#fbdad6", "#96191b"),
         "cancelled": ("Stopped", "#ffedc2", "#7a4f00"), "skipped": ("Not Run", "#eceeec", "#4d5a51")}


def clock(at: datetime) -> str:
    return f"{at.hour % 12 or 12}:{at:%M %p}"


def next_time(hour: int, minute: int, now: datetime) -> datetime:
    """The next time the clock shows this."""
    at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return at if at > now else at + timedelta(days=1)


def summary(project, key: str) -> str:
    """The panel's main settings, for hovering over a step."""
    if key == "sparse":
        return "Made from the calibration. It has no settings of its own."
    if key == "dense":
        o = DenseOptions.of(project)
        lines = [("Engine", dict(ENGINES)[o.engine]),
                 ("Image Scale", f"1/{round(1 / o.scale)}" if o.scale < 1 else "Full"),
                 ("Point Density", next((t for k, t, _ in DENSITIES if k == o.density), o.density)),
                 ("Minimum Matches", o.min_matches), ("Noise Filtering", o.noise.title()),
                 ("Thinning", "On" if o.thin else "Off")]
    else:
        o, unit = OrthoOptions.of(project), project.crs.unit
        extras = [name for on, name in (
            (o.opaque, "GeoTIFF without transparency"), (o.tiles, "Google Maps tiles and KML"),
            (o.grid_xyz, "Grid XYZ"), (o.grid_las, "Grid LAS"), (o.grid_laz, "Grid LAZ"),
            (o.dtm, "Ground model"), (o.contour_shp, "Contours SHP"),
            (o.contour_dxf, "Contours DXF"), (o.contour_pdf, "Contours PDF")) if on]
        lines = [("Resolution", f"{o.resolution} x GSD" if o.resolution else f"{o.custom:g} {unit}"),
                 ("Noise Filtering", "On" if o.noise_filter else "Off"),
                 ("Surface Smoothing", dict(SMOOTHING)[o.smoothing]),
                 ("Extra Files", ", ".join(extras) or "None")]
    return "\n".join(f"{name}: {value}" for name, value in lines)


class QueueWindow(QWidget):
    report_requested = Signal()

    def __init__(self, state: AppState, page, save, parent: QWidget):
        """page: the Processing page, which runs the steps. save: saves quietly, True if it did."""
        super().__init__(parent, Qt.WindowType.Window)
        self.state, self.page, self.save = state, page, save
        self.phase = SETUP
        self.keys: list[str] = []
        self.status: dict[str, str] = {}
        self.details: dict[str, str] = {}
        self._locked: dict = {}
        self._tips: dict[str, str] = {}
        self._current: str | None = None
        self._stop_after = False
        self._begun = self._step_begun = 0.0
        self._start_at: datetime | None = None
        self._rest_at: float | None = None  # when Sleep or Shut Down happens
        self._after = "on"
        self._bar = self._message = self._foot = None
        self._clock = QTimer(self, interval=1000)
        self._clock.timeout.connect(self._tick)
        self.setObjectName("queue")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(
            f"QWidget#queue {{ background: {theme.PAGE}; }}"
            f"QFrame#job {{ background: {theme.SOFT}; border: 1px solid {theme.BORDER}; "
            "border-radius: 10px; }")
        self.setWindowTitle(JOB)
        self.setFixedWidth(660)
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(0, 0, 0, 0)
        self._body: QWidget | None = None
        page.step_progress.connect(self._progress)
        page.step_ended.connect(self._step_ended)
        state.project_replaced.connect(self._replaced)

    @property
    def active(self) -> bool:
        return self.phase in (WAITING, RUNNING)

    def open(self) -> None:
        if self.phase == ENDED and not self.isVisible():
            self.phase = SETUP  # its result has been seen
        self._draw()
        if self.isMinimized():
            self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()

    # Drawing -------------------------------------------------------------

    def _draw(self) -> None:
        if self._body is not None:
            self._outer.removeWidget(self._body)
            self._body.hide()
            self._body.deleteLater()
        self._bar = self._message = self._foot = None
        self._body = QWidget()
        column = QVBoxLayout(self._body)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        inside = QVBoxLayout()
        inside.setContentsMargins(20, 16, 20, 18)
        inside.setSpacing(10)
        title = {SETUP: self.state.project.name, WAITING: "Waiting to Start", RUNNING: "Running",
                 ENDED: "Finished" if all(v == "done" for v in self.status.values())
                 else "Stopped"}[self.phase]
        if self.phase == ENDED:
            title += f" {clock(self._ended)}"
        column.addWidget(QLabel(f"{JOB}  ·  {title}", objectName="banner",
                                textFormat=Qt.TextFormat.PlainText))
        column.addLayout(inside)
        self._draw_setup(inside) if self.phase == SETUP else self._draw_steps(inside)
        self._outer.addWidget(self._body)
        self.adjustSize()

    def _row(self, number: int, title: str, detail: str, side: QWidget, tip: str):
        frame = QFrame(objectName="job")
        frame.setToolTip(tip)
        grid = QGridLayout(frame)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.setColumnStretch(1, 1)
        digit = QLabel(str(number))
        digit.setFixedWidth(26)
        digit.setStyleSheet(f"font-size: 15pt; font-weight: 600; color: {theme.STRONG};")
        grid.addWidget(digit, 0, 0, 2, 1)
        name = QLabel(f"<b>{title}</b>")
        name.setStyleSheet("font-size: 11pt;")
        grid.addWidget(name, 0, 1)
        text = muted(detail)
        grid.addWidget(text, 1, 1)
        grid.addWidget(side, 0, 2, 2, 1, Qt.AlignmentFlag.AlignVCenter)
        return frame, grid, text

    def _condition(self, key: str) -> tuple[bool, str]:
        """Whether a step's result is current, and words for it."""
        project, stage = self.state.project, next(s for s in STEPS if s.key == key)
        if not self.page.made(stage):
            return False, "Not made yet"
        if project.settings.get(STALE[key]):
            return False, "Not current: something it was made from changed"
        if {"dense": dense_changed, "ortho": ortho_changed}.get(key, lambda p: False)(project):
            return False, "Settings changed since it was made"
        return True, "Already current"

    def _draw_setup(self, column) -> None:
        column.addWidget(muted("Runs the steps you turn on, in this order, with the settings on the "
                               "Processing page. Hover over a step to see them. Calibration never "
                               "runs from here."))
        self.switches: dict[str, OnOff] = {}
        needed = False
        for number, stage in enumerate(STEPS, 1):
            current, words = self._condition(stage.key)
            switch = self.switches[stage.key] = OnOff()
            # The orthomosaic is draped on the dense cloud, so a new cloud makes it out of date.
            switch.setChecked(not current or (stage.key == "ortho" and needed))
            needed = needed or (stage.key == "dense" and not current)
            switch.toggled.connect(lambda _: self._check_start())
            column.addWidget(self._row(number, stage.title, words, switch,
                                       summary(self.state.project, stage.key))[0])
        if changed_points(self.state.project):
            note = QLabel("⚠ Points or marks changed since the calibration. The queue uses the "
                          "calibration as it is. Re-optimize first to include them.", wordWrap=True)
            note.setStyleSheet("color: #8a5a00; font-weight: 600;")
            column.addWidget(note)
        frame = QFrame(objectName="job")
        grid = QGridLayout(frame)
        grid.setContentsMargins(14, 10, 14, 10)
        grid.setHorizontalSpacing(14)
        grid.setColumnStretch(3, 1)
        self.when = ChipRow((("Now", "now"), ("At a Set Time", "at")))
        self.at = QTimeEdit(QTime.fromString(str(settings().value("queue_time", "22:00")), "HH:mm"))
        self.at.setDisplayFormat("h:mm AP")
        self.at.setButtonSymbols(QTimeEdit.ButtonSymbols.NoButtons)
        self.at.setFixedWidth(84)
        self.at.setStyleSheet(f"QTimeEdit {{ background: {theme.CARD}; border: 1px solid "
                              f"{theme.BORDER}; border-radius: 8px; padding: 5px 8px; }}")
        self.at.hide()
        self.when.currentIndexChanged.connect(lambda i: self.at.setVisible(i == 1))
        self.after = ChipRow(AFTER)
        self.after.setToolTip("Happens after a one-minute countdown you can call off.\n"
                              "Also happens if a step fails, but not if you stop the queue.")
        for row, (label, widget) in enumerate((("Start", self.when), ("When Finished", self.after))):
            grid.addWidget(QLabel(f"<b>{label}</b>"), row, 0)
            grid.addWidget(widget, row, 1)
        grid.addWidget(self.at, 0, 2)
        column.addWidget(frame)
        foot = QHBoxLayout()
        foot.addWidget(muted("The PC stays awake while the queue runs."), 1)
        foot.addWidget(button("Cancel", self.close))
        self.start_button = button("Start Queue", self.start, primary=True)
        foot.addWidget(self.start_button)
        column.addLayout(foot)
        self._check_start()

    def _check_start(self) -> None:
        ready = self.state.project.results.model is not None and not self.page.busy
        self.start_button.setEnabled(ready and any(s.isChecked() for s in self.switches.values()))

    def _draw_steps(self, column) -> None:
        for number, key in enumerate(self.keys, 1):
            stage = next(s for s in STEPS if s.key == key)
            words, back, ink = PILLS[self.status[key]]
            pill = QLabel(words, alignment=Qt.AlignmentFlag.AlignCenter)
            pill.setStyleSheet(f"background: {back}; color: {ink}; border-radius: 11px; "
                               "padding: 4px 12px; font-weight: 600;")
            frame, grid, text = self._row(number, stage.title, self.details[key], pill,
                                          self._tips[key])
            if self.status[key] == "running":
                self._message = text
                self._bar = QProgressBar()
                self._bar.setRange(0, 100)
                self._bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
                grid.addWidget(self._bar, 2, 1, 1, 2)
            column.addWidget(frame)
        foot = QHBoxLayout()
        self._foot = muted()
        foot.addWidget(self._foot, 1)
        if self.phase == WAITING:
            foot.addWidget(button("Start Now", self._begin, primary=True))
            foot.addWidget(button("Cancel Queue", self.stop))
        elif self.phase == RUNNING:
            self.later = button("Stop After This Step", self._ask_stop_after)
            self.later.setEnabled(not self._stop_after)
            foot.addWidget(self.later)
            now = button("Stop Now", self.stop)
            now.setObjectName("danger")
            foot.addWidget(now)
        elif self._rest_at is not None:
            foot.addWidget(button(f"Cancel {dict((k, t) for t, k in AFTER)[self._after]}",
                                  self._call_off, primary=True))
        else:
            foot.addWidget(button("View Quality Report", self.report_requested.emit, primary=True))
            foot.addWidget(button("Close", self.close))
        column.addLayout(foot)
        self._words()

    def _words(self) -> None:
        """The line at the foot, which changes with the clock."""
        if self._foot is None:
            return
        after = dict((k, t) for t, k in AFTER)[self._after]
        if self.phase == WAITING:
            late = datetime.now() >= self._start_at
            text = ("Starts when the current processing finishes." if late else
                    f"Starts at {clock(self._start_at)}. Keep the app open.")
        elif self.phase == RUNNING:
            text = f"Running for {duration(time.monotonic() - self._begun)}."
            text += " Stops after this step." if self._stop_after else f" When finished: {after}."
        elif self._rest_at is not None:
            text = f"{after} in {max(round(self._rest_at - time.monotonic()), 0)} s."
        else:
            text = "The Processing log has the details."
        self._foot.setText(text)

    # Running -------------------------------------------------------------

    def start(self) -> None:
        project = self.state.project
        if self.state.path is None or project.results.model is None or self.page.busy:
            return
        self.keys = [s.key for s in STEPS if self.switches[s.key].isChecked()]
        if not self.keys:
            return
        self.status = dict.fromkeys(self.keys, "waiting")
        self.details = dict.fromkeys(self.keys, "Waiting")
        self._tips = {key: summary(project, key) for key in self.keys}
        self._locked = {key: copy.deepcopy(project.settings.get(key)) for key in LOCKED}
        self._after = self.after.currentData()
        self._stop_after, self._rest_at, self._current = False, None, None
        power.keep_awake(True)
        self._clock.start()
        if self.when.currentData() == "at":
            at = self.at.time()
            settings().setValue("queue_time", at.toString("HH:mm"))
            self._start_at = next_time(at.hour(), at.minute(), datetime.now())
            self.phase = WAITING
            self.state.add_log(INFO, f"{JOB} set to start at {clock(self._start_at)}.")
            self._draw()
            self.page.refresh()
        else:
            self._begin()

    def _begin(self) -> None:
        if self.page.busy:
            return
        self.phase, self._begun = RUNNING, time.monotonic()
        names = ", ".join(s.title for s in STEPS if s.key in self.keys)
        self.state.add_log(INFO, f"{JOB} started: {names}.", opens=JOB)
        self._next()

    def _next(self) -> None:
        key = next((k for k in self.keys if self.status[k] == "waiting"), None)
        if key is None or self._stop_after:
            self._end(stopped=key is not None)
            return
        self._current, self._step_begun = key, time.monotonic()
        self.status[key], self.details[key] = "running", "Starting"
        self._draw()
        if not self.page.run(next(s for s in STEPS if s.key == key), self._locked):
            self._step_ended(key, "failed", "It could not be started.")

    def _progress(self, fraction: float, message: str) -> None:
        if self.phase == RUNNING and self._bar is not None:
            self._bar.setValue(int(fraction * 100))
            self._message.setText(message)

    def _step_ended(self, key: str, outcome: str, message: str) -> None:
        if self.phase != RUNNING or key not in ("", self._current):  # "": stopped by closing
            return
        key = self._current
        self._current = None
        took = duration(time.monotonic() - self._step_begun)
        self.status[key] = outcome
        self.details[key] = {"done": f"Finished in {took}", "failed": message,
                             "cancelled": f"Stopped after {took}"}[outcome]
        if outcome == "done":
            if self.save():
                # After this step's own handlers have returned.
                QTimer.singleShot(0, self._continue)
                return
            self.details[key] += ", but the project couldn't be saved"
            outcome = "failed"
            self.status[key] = outcome
        self._end(stopped=outcome == "cancelled")

    def _continue(self) -> None:
        if self.phase == RUNNING and self._current is None:
            self._next()

    def _ask_stop_after(self) -> None:
        self._stop_after = True
        self.later.setEnabled(False)
        self._words()

    def stop(self) -> None:
        if self.phase == WAITING:
            self.state.add_log(INFO, f"{JOB} was cancelled before it started.")
            self._finish_up()
            self.phase = SETUP
            self._draw()
            self.page.refresh()
        elif self.phase == RUNNING:
            self._stop_after = True
            self.page.cancel()

    def _end(self, stopped: bool) -> None:
        self.phase, self._ended = ENDED, datetime.now()
        for key, value in self.status.items():
            if value == "waiting":
                self.status[key], self.details[key] = "skipped", "Not run: the queue stopped"
        failed = "failed" in self.status.values()
        took = duration(time.monotonic() - self._begun)
        kind, words = ((ERROR, "stopped because a step failed") if failed else
                       (INFO, "was stopped") if stopped else (DONE, f"finished in {took}"))
        self.state.add_log(kind, f"{JOB} {words}.", closes=JOB)
        rest = self._after != "on" and not stopped
        if rest and not self.save():
            rest = False
            self.state.add_log(WARNING, "The PC was left on because the project couldn't be saved.")
        self._finish_up()
        if rest:
            self._rest_at = time.monotonic() + COUNTDOWN
            power.keep_awake(True)  # until the countdown is over
            self._clock.start()
        self._draw()
        self.show()
        if rest:
            self.raise_()
        self.page.refresh()

    def _finish_up(self) -> None:
        self._clock.stop()
        self._start_at = self._rest_at = None
        power.keep_awake(False)

    def _call_off(self) -> None:
        self._finish_up()
        self._draw()

    def _tick(self) -> None:
        if self.phase == WAITING and datetime.now() >= self._start_at and not self.page.busy:
            self._begin()
            return
        if self._rest_at is not None and time.monotonic() >= self._rest_at:
            self._finish_up()
            self._draw()
            if self.page.busy:  # someone is here and has started something else
                return
            work = power.sleep if self._after == "sleep" else power.shut_down
            if not work():
                self.state.add_log(WARNING, "Windows did not allow the PC to "
                                   + ("sleep." if self._after == "sleep" else "shut down."))
            return
        self._words()

    def _replaced(self) -> None:
        """Another project was opened. The queue belonged to the one before."""
        self._finish_up()
        self.phase, self._current = SETUP, None
        self.close()
        self.page.refresh()

    def closeEvent(self, event):
        if self._rest_at is not None:
            self._call_off()  # closing the countdown must not leave it running unseen
        super().closeEvent(event)
