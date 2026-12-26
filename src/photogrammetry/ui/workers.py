"""Run slow work off the UI thread behind a modal progress dialog."""

from __future__ import annotations

import time
import traceback

from PySide6.QtCore import QEventLoop, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
                               QWidget)

from . import theme
from .popup import Overlay, shake
from .widgets import SHADOW, Card, muted


class _Task(QThread):
    progress = Signal(float, str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.result = None
        self.error: tuple[Exception, str] | None = None

    def run(self):
        try:
            self.result = self.fn(lambda f, m: self.progress.emit(f, m))
        except Exception as exc:  # shown to the user below
            self.error = exc, traceback.format_exc()


class Cancelled(Exception):
    pass


class _Bar(QProgressBar):
    """A progress bar with a light band moving along it, so it never looks stuck."""

    def __init__(self):
        super().__init__()
        self._at = 0.0
        self._clock = QTimer(self, interval=40)
        self._clock.timeout.connect(self._move)
        self._clock.start()

    def _move(self) -> None:
        self._at = (self._at + 0.018) % 1.0
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.maximum() <= 0:
            return  # the busy style moves by itself
        done = self.width() * max(self.value(), 0) / self.maximum()
        if done < 8:
            return
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        inside = QPainterPath()
        inside.addRoundedRect(QRectF(0, 0, done, self.height()), 8, 8)
        qp.setClipPath(inside)
        x = self._at * (done + 120) - 60
        light = QLinearGradient(x - 60, 0, x + 60, 0)
        for stop, alpha in ((0.0, 0), (0.5, 130), (1.0, 0)):
            light.setColorAt(stop, QColor(255, 255, 255, alpha))
        qp.fillRect(QRectF(x - 60, 0, 120, self.height()), light)


class _Card(Card):
    def paintEvent(self, event):
        super().paintEvent(event)
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.setPen(QPen(QColor(theme.STRONG), 1.6))
        qp.drawRoundedRect(QRectF(self.rect()).adjusted(SHADOW, SHADOW, -SHADOW, -SHADOW), 12, 12)


class _Progress(Overlay):
    """A card with the task's name, what it is doing and how far along it is."""

    def __init__(self, parent: QWidget, title: str, cancellable: bool):
        card = _Card(title)
        card.setFixedWidth(460)
        super().__init__(parent, card)
        self.setWindowTitle(title)
        self.message = QLabel("Starting…", wordWrap=True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setMinimumHeight(36)
        card.body.addWidget(self.message)
        self.bar = _Bar()
        self.bar.setRange(0, 0)  # busy until the first report
        self.bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card.body.addWidget(self.bar)
        foot = QHBoxLayout()
        self.timer = muted("Running for 0 s")
        foot.addWidget(self.timer, 1)
        self.cancel = None
        if cancellable:
            self.cancel = QPushButton("Cancel")
            self.cancel.setCursor(Qt.CursorShape.PointingHandCursor)
            self.cancel.setAutoDefault(False)
            foot.addWidget(self.cancel)
        card.body.addLayout(foot)
        self._started = time.monotonic()
        clock = QTimer(self, interval=500)
        clock.timeout.connect(self._tick)
        clock.start()

    def _tick(self) -> None:
        spent = int(time.monotonic() - self._started)
        self.timer.setText(f"Running for {spent // 60} min {spent % 60:02d} s" if spent >= 60
                           else f"Running for {spent} s")

    def show_progress(self, fraction: float, message: str) -> None:
        self.bar.setRange(0, 1000)
        self.bar.setValue(min(999, int(fraction * 1000)))
        self.message.setText(message)

    def reject(self):  # Esc must not hide the dialog while work continues
        shake(self.card)


def run_task(parent: QWidget, title: str, fn, cancellable: bool = False):
    """Call fn(progress) on a thread. Returns its result, or None if it failed.

    When cancellable, pressing Cancel makes the next progress() call raise.
    """
    dialog = _Progress(parent, title, cancellable)
    stop = []
    if dialog.cancel:
        def ask():
            stop.append(True)
            dialog.cancel.setEnabled(False)
            dialog.cancel.setText("Stopping…")

        dialog.cancel.clicked.connect(ask)

    def work(progress):
        def report(fraction, message):
            if stop:
                raise Cancelled
            progress(fraction, message)

        return fn(report)

    task = _Task(work)

    task.progress.connect(dialog.show_progress)
    loop = QEventLoop()
    task.finished.connect(loop.quit)
    dialog.show()
    task.start()
    loop.exec()
    task.wait()
    dialog.accept()
    dialog.deleteLater()
    if task.error and not isinstance(task.error[0], Cancelled):
        exc, detail = task.error
        box = QMessageBox(QMessageBox.Icon.Critical, title, str(exc) or type(exc).__name__, parent=parent)
        box.setDetailedText(detail)
        box.exec()
        return None
    return task.result
