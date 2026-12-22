"""Run slow work off the UI thread behind a modal progress dialog."""

from __future__ import annotations

import traceback

from PySide6.QtCore import QEventLoop, Qt, QThread, Signal
from PySide6.QtWidgets import QMessageBox, QProgressDialog, QWidget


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


class _Progress(QProgressDialog):
    def reject(self):  # Esc must not hide the dialog while work continues
        pass


def run_task(parent: QWidget, title: str, fn):
    """Call fn(progress) on a thread. Returns its result, or None if it failed."""
    dialog = _Progress(title, "", 0, 0, parent)
    dialog.setWindowTitle(title)
    dialog.setCancelButton(None)
    dialog.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
    dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
    dialog.setMinimumDuration(0)
    dialog.setMinimumWidth(360)

    task = _Task(fn)

    def show(fraction, message):
        dialog.setMaximum(1000)
        dialog.setValue(min(999, int(fraction * 1000)))
        dialog.setLabelText(message)

    task.progress.connect(show)
    loop = QEventLoop()
    task.finished.connect(loop.quit)
    dialog.show()
    task.start()
    loop.exec()
    task.wait()
    dialog.close()
    dialog.deleteLater()
    if task.error:
        exc, detail = task.error
        box = QMessageBox(QMessageBox.Icon.Critical, title, str(exc) or type(exc).__name__, parent=parent)
        box.setDetailedText(detail)
        box.exec()
        return None
    return task.result
