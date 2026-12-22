"""Accuracy report preview and PDF export."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QMarginsF, QRectF, Qt
from PySide6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMessageBox, QTextBrowser, QWidget

from photogrammetry.core import report_html

from .state import AppState
from .widgets import Card, button
from .workers import run_task


def write_pdf(html: str, path: str | Path) -> int:
    """Write the report section by section so headings stay with their content.

    Returns the number of pages.
    """
    writer = QPdfWriter(str(path))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.Letter))
    writer.setPageMargins(QMarginsF(0.6, 0.6, 0.6, 0.6), QPageLayout.Unit.Inch)
    writer.setResolution(96)
    width, height = writer.width(), writer.height()
    painter = QPainter()
    if not painter.begin(writer):
        raise OSError(f"Couldn't write {path}")
    pages, y = 1, 0.0
    try:
        for section in split_sections(html):
            document = QTextDocument()
            document.documentLayout().setPaintDevice(writer)
            document.setDocumentMargin(0)
            document.setHtml(section)
            document.setTextWidth(width)
            tall = document.size().height()
            y += 20 if y else 0  # space between sections
            if y > 0 and y + tall > height:
                writer.newPage()
                pages, y = pages + 1, 0.0
            offset = 0.0
            while True:  # a section longer than a page runs over several
                painter.save()
                painter.translate(0, y - offset)
                document.drawContents(painter, QRectF(0, offset, width, height - y))
                painter.restore()
                if tall - offset <= height - y:
                    break
                offset += height - y
                writer.newPage()
                pages, y = pages + 1, 0.0
            y += tall - offset
    finally:
        painter.end()
    return pages


def split_sections(html: str) -> list[str]:
    """One complete HTML document per heading, never a heading on its own."""
    head, _, body = html.partition("<body>")
    body = body.removesuffix("</body></html>")
    sections, pending = [], ""
    for chunk in re.split(r"(?=<h[23]>)", body):
        if re.fullmatch(r"<h[23]>[^<]*</h[23]>", chunk):
            pending += chunk
        elif chunk:
            sections.append(f"{head}<body>{pending}{chunk}</body></html>")
            pending = ""
    if pending:
        sections.append(f"{head}<body>{pending}</body></html>")
    return sections


class ReportPage(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self._stale = True
        self._html = ""
        box = QHBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        card = Card("Accuracy Report")
        card.setFixedWidth(840)
        bar = QHBoxLayout()
        bar.addStretch(1)
        bar.addWidget(button("Refresh", self.rebuild))
        bar.addWidget(button("Export PDF…", self.export, primary=True))
        card.body.addLayout(bar)
        self.view = QTextBrowser()
        # The report is a printed page, so its paper is always white.
        self.view.setStyleSheet("QTextBrowser { background: white; border: none; }")
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        card.body.addWidget(self.view, 1)
        box.addStretch(1)
        box.addWidget(card)
        box.addStretch(1)
        for signal in (state.project_replaced, state.photos_changed, state.points_changed,
                       state.crs_changed, state.products_changed):
            signal.connect(self._invalidate)

    def _invalidate(self) -> None:
        self._stale = True
        if self.isVisible():
            self.rebuild()

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self.rebuild()

    def rebuild(self) -> None:
        html = run_task(self, "Building report", lambda _p: report_html.render(self.state.project))
        if html is not None:
            self._html, self._stale = html, False
            self.view.setHtml(html)

    def export(self) -> None:
        if self._stale:
            self.rebuild()
        start = str((self.state.path.parent if self.state.path else Path.home())
                    / f"{self.state.project.name} report.pdf")
        path, _ = QFileDialog.getSaveFileName(self, "Export report", start, "PDF (*.pdf)")
        if path:
            try:
                write_pdf(self._html, path)
            except OSError as exc:
                QMessageBox.critical(self, "Export report", str(exc))
                return
            self.state.message.emit(f"Report saved to {path}")
