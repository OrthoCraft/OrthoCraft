"""Log Output: the processing log with date and time, newest at the bottom."""

from __future__ import annotations

from datetime import date
from html import escape
from pathlib import Path

from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QMessageBox, QTextBrowser, QVBoxLayout,
                               QWidget)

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
        balance = QWidget()  # keeps the title centred beside the button
        balance.setFixedSize(self.export_button.sizeHint().width(), 1)
        head.addWidget(balance)
        head.addStretch(1)
        head.addWidget(heading("Log Output"))
        head.addStretch(1)
        head.addWidget(self.export_button)
        column.addLayout(head)
        column.addWidget(rule())
        self.text = QTextBrowser(objectName="log")
        self.text.setMinimumHeight(160)
        column.addWidget(self.text, 1)
        state.log_added.connect(self.reload)
        state.project_replaced.connect(self.reload)
        self.reload()

    def reload(self) -> None:
        self.export_button.setEnabled(bool(self.state.log.entries))
        if not self.state.log.entries:
            self.text.setHtml("<p style='color:#7b877d'>Processing messages appear here.</p>")
            return
        rows = "".join(self._row(e) for e in self.state.log.entries[-600:])
        self.text.setHtml(f"<table width='100%' cellspacing='0' cellpadding='4'>{rows}</table>")
        self._bottom()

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
