"""Log Output: the processing log with date and time, newest at the bottom."""

from __future__ import annotations

import shutil
from datetime import date
from html import escape
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QMessageBox, QPlainTextEdit, QPushButton,
                               QTextBrowser, QVBoxLayout, QWidget)

from photogrammetry.core import detail
from photogrammetry.core.log import DONE, ERROR, WARNING, Entry

from . import theme
from .state import AppState
from .widgets import button, heading, rule

# kind: (row colour, text colour, lead)
STYLES = {WARNING: ("#fff4dc", "#8a5a00", "\u26a0 <b>Warning:</b> "),
          ERROR: ("#fdecea", "#b3261e", "\u2715 <b>Error:</b> "),
          DONE: ("", "#2f7d4a", "\u2713 ")}


class LogView(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        self.export_button = button("Export Log", self.export)
        self.detail_button = QPushButton("Detailed")
        self.detail_button.setCheckable(True)
        self.detail_button.setChecked(True)
        self.detail_button.setToolTip("Switch between every step as it happens and the short summary.")
        self.detail_button.toggled.connect(lambda _: self.reload())
        head.addWidget(self.detail_button)
        head.addStretch(1)
        head.addWidget(heading("Log Output"))
        head.addStretch(1)
        head.addWidget(self.export_button)
        column.addLayout(head)
        column.addWidget(rule())
        self.text = QTextBrowser(objectName="log")
        self.text.setMinimumHeight(160)
        column.addWidget(self.text, 1)
        self.steps = QPlainTextEdit(objectName="log")
        self.steps.setMinimumHeight(160)
        self.steps.setReadOnly(True)
        self.steps.setMaximumBlockCount(5000)  # the file keeps everything
        self.steps.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.steps.setPlaceholderText("Processing messages appear here.")
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        font.setPointSize(9)
        self.steps.setFont(font)
        column.addWidget(self.steps, 1)
        self._tail: detail.Tail | None = None
        self._clock = QTimer(self, interval=500)
        self._clock.timeout.connect(self._follow)
        self._clock.start()
        state.log_added.connect(self.reload)
        state.project_replaced.connect(self.reload)
        self.reload()

    def _follow(self) -> None:
        """Add the detailed log's new lines, staying at the bottom if already there."""
        path = self.state.detail_log
        if self._tail is None or self._tail.path != path:
            self.steps.clear()
            self._tail = detail.Tail(path, last=300_000) if path else None
        if self._tail is None or not self.detail_button.isChecked():
            return
        lines = self._tail.lines()
        if not lines:
            return
        bar = self.steps.verticalScrollBar()
        down = bar.value() >= bar.maximum() - 3
        self.steps.appendPlainText("\n".join(lines))
        if down:
            bar.setValue(bar.maximum())

    def reload(self) -> None:
        detailed = self.detail_button.isChecked()
        self.detail_button.setText("Summary" if detailed else "Detailed")
        self.steps.setVisible(detailed)
        self.text.setVisible(not detailed)
        self._follow()
        self.export_button.setEnabled(bool(self.state.log.entries))
        if not self.state.log.entries:
            self.text.setHtml("<p style='color:#7b877d'>Processing messages appear here.</p>")
            return
        rows = "".join(self._row(e) for e in self.state.log.entries[-600:])
        bar = self.text.verticalScrollBar()
        at, down = bar.value(), bar.value() >= bar.maximum() - 3
        self.text.setHtml(f"<table width='100%' cellspacing='0' cellpadding='4'>{rows}</table>")
        if down:  # someone reading further up is left there
            self._bottom()
        else:
            bar.setValue(at)

    def retheme(self) -> None:
        self.reload()

    def _bottom(self) -> None:
        bar = self.text.verticalScrollBar()
        bar.setValue(bar.maximum())

    def showEvent(self, event):
        super().showEvent(event)
        self._bottom()

    @staticmethod
    def _row(entry: Entry) -> str:
        fill, colour, lead = STYLES.get(entry.kind, ("", "#1f2a22", ""))
        fill, colour = theme.tone(fill), theme.tone(colour)
        fill = f" bgcolor='{fill}'" if fill else ""
        grey = "style='color:#6b776d; white-space:nowrap'"
        return (f"<tr{fill}><td {grey}>{entry.date}&nbsp;&nbsp;</td>"
                f"<td {grey}>{entry.time}&nbsp;&nbsp;</td>"
                f"<td width='100%' style='color:{colour}'>{lead}{escape(entry.message)}</td></tr>")

    def export(self) -> None:
        project = self.state.project
        today = date.today().isoformat()
        folder = self.state.path.parent if self.state.path else Path.home()
        steps = self.state.detail_log
        if self.detail_button.isChecked() and steps and steps.is_file():
            path, _ = QFileDialog.getSaveFileName(
                self, "Export Log", str(folder / f"{project.name} Detailed Log {today}.log"),
                "Log (*.log *.txt)")
            if not path:
                return
            try:
                shutil.copyfile(steps, path)
            except OSError as exc:
                QMessageBox.critical(self, "Export Log", str(exc))
                return
            self.state.message.emit(f"Log saved to {path}")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Log", str(folder / f"{project.name} Log {today}.md"), "Markdown (*.md)")
        if not path:
            return
        try:
            Path(path).write_text(self.state.log.export(project), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Export Log", str(exc))
            return
        self.state.message.emit(f"Log saved to {path}")
