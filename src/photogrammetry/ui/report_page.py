"""The quality report window and PDF export."""

from __future__ import annotations

import re
from html import unescape
from pathlib import Path

from PySide6.QtCore import QMarginsF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QKeySequence, QPageLayout, QPageSize, QPainter,
                           QPdfWriter, QShortcut, QTextDocument)
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QMessageBox, QTextBrowser, QVBoxLayout,
                               QWidget)

from photogrammetry.core import report_html

from . import actions
from .new_project_dialog import settings
from .state import AppState
from .widgets import button, heading
from .workers import run_task


FOOTER = 30  # room kept at the foot of each page


def write_pdf(html: str, path: str | Path) -> int:
    """Write the report as a PDF. Returns the number of pages."""
    writer = QPdfWriter(str(path))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.Letter))
    writer.setPageMargins(QMarginsF(0.6, 0.6, 0.6, 0.6), QPageLayout.Unit.Inch)
    writer.setResolution(96)
    painter = QPainter()
    if not painter.begin(writer):
        raise OSError(f"Couldn't write {path}")
    try:
        return paint_pages(html, painter, writer, writer.width(), writer.height(), writer.newPage)
    finally:
        painter.end()


def paint_pages(html: str, painter: QPainter, device, width: int, height: int, new_page) -> int:
    """Paint section by section so headings stay with their content."""
    found = re.search(r"<title>(.*?)</title>", html)
    name = unescape(found.group(1)) if found else ""
    body = height - FOOTER
    pages, y = 1, 0.0

    def footer():
        painter.save()
        painter.fillRect(QRectF(0, height - 18, width, 2), QColor("#a3d3ad"))
        font = QFont("Segoe UI")
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(QColor("#647c6b"))
        row = QRectF(0, height - 15, width, 15)
        painter.drawText(row, Qt.AlignmentFlag.AlignLeft, f"{name}  ·  Quality Report")
        painter.drawText(row, Qt.AlignmentFlag.AlignRight, f"Page {pages}")
        painter.restore()

    def turn():
        nonlocal pages, y
        footer()
        new_page()
        pages, y = pages + 1, 0.0

    for section in split_sections(html):
        document = QTextDocument()
        document.documentLayout().setPaintDevice(device)
        document.setDocumentMargin(0)
        document.setHtml(section)
        document.setTextWidth(width)
        tall = document.size().height()
        y += 12 if y else 0  # space between sections
        if y > 0 and y + tall > body:
            turn()
        offset = 0.0
        while True:  # a section longer than a page runs over several
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.translate(0, y - offset)
            document.drawContents(painter, QRectF(0, offset, width, body - y))
            painter.restore()
            if tall - offset <= body - y:
                break
            offset += body - y
            turn()
        y += tall - offset
    footer()
    return pages


def split_sections(html: str) -> list[str]:
    """One complete HTML document per heading, never a heading on its own."""
    head, _, body = html.partition("<body>")
    body = body.removesuffix("</body></html>")
    sections, pending = [], ""
    for chunk in re.split(r"(?=<h[23][ >])", body):
        if re.fullmatch(r"<h[23][^>]*>(?:(?!</h[23]>).)*</h[23]>", chunk, re.S):
            pending += chunk
        elif chunk:
            sections.append(f"{head}<body>{pending}{chunk}</body></html>")
            pending = ""
    if pending:
        sections.append(f"{head}<body>{pending}</body></html>")
    return sections


class ReportWindow(QWidget):
    """The quality report in its own window. The app stays usable behind it."""

    def __init__(self, state: AppState, parent: QWidget):
        super().__init__(parent, Qt.WindowType.Window)
        self.state = state
        self._stale = True
        self._html = ""
        self.setObjectName("report")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        box = QVBoxLayout(self)
        box.setContentsMargins(12, 10, 12, 12)
        bar = QHBoxLayout()
        self.title = heading("Quality Report")
        bar.addWidget(self.title)
        bar.addStretch(1)
        bar.addWidget(button("Export PDF", self.export, primary=True))
        box.addLayout(bar)
        self.view = QTextBrowser()
        # The report is a printed page, so its paper is always white.
        self.view.setStyleSheet("QTextBrowser { background: white; border: none; }")
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        box.addWidget(self.view, 1)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.close)
        # A short wait, so several changes in a row make one rebuild.
        self._soon = QTimer(self, singleShot=True, interval=300)
        self._soon.timeout.connect(self.rebuild)
        for signal in (state.crs_changed, state.products_changed):
            signal.connect(self._invalidate)
        state.project_replaced.connect(self._replaced)
        self.resize(780, 860)
        saved = settings().value("report_window")
        if saved:
            self.restoreGeometry(saved)

    def open(self, section: str = "") -> None:
        self.setWindowTitle(f"{self.state.project.name} Quality Report")
        self.title.setText(self.windowTitle())
        if self.isMinimized():
            self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()
        actions.ensure_preview(self.state, self)
        if self._stale:
            self.rebuild()
        if section:
            self.view.scrollToAnchor(section)
        else:
            self.view.verticalScrollBar().setValue(0)

    def _replaced(self) -> None:
        self._stale = True
        self.close()

    def _invalidate(self) -> None:
        self._stale = True
        if self.isVisible():
            self._soon.start()

    def rebuild(self) -> None:
        if not self._stale:
            return
        at = self.view.verticalScrollBar().value()
        html = run_task(self, "Building report", lambda p: report_html.render(
            self.state.project, lambda f: p(f, "")))
        if html is not None:
            self._html, self._stale = html, False
            self.view.setHtml(html)
            self.view.verticalScrollBar().setValue(at)

    def hideEvent(self, event):
        settings().setValue("report_window", self.saveGeometry())
        super().hideEvent(event)

    def export(self) -> None:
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
