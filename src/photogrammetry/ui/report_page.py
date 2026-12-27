"""The quality report window and PDF export."""

from __future__ import annotations

import re
from html import unescape
from pathlib import Path

from PySide6.QtCore import QMarginsF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QKeySequence, QPageLayout, QPageSize, QPainter,
                           QPdfWriter, QPicture, QShortcut, QTextDocument)
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLineEdit, QMessageBox, QTextBrowser,
                               QVBoxLayout, QWidget)

from photogrammetry.core import asprs, changes, densereport, report_html
from photogrammetry.core.project import ROLE_CHECK, UNITS

from . import actions
from .class_guide import WIDTH as GUIDE_WIDTH, ClassGuide
from .new_project_dialog import settings
from .state import AppState
from .widgets import button, heading, muted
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


def paint_pages(html: str, painter: QPainter, device, width: int, height: int, new_page,
                total: int = 0) -> int:
    """Paint section by section so headings stay with their content."""
    if not total:  # laid out once on nothing, to know how many pages there are
        unseen = QPicture()
        dry = QPainter(unseen)
        total = paint_pages(html, dry, device, width, height, lambda: None, total=-1)
        dry.end()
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
        painter.drawText(row, Qt.AlignmentFlag.AlignRight, f"Page {pages} of {total}")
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
        self._points: list = []  # as they were when the report was built
        self.setObjectName("report")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._run = None  # the accuracy assessment the report was built from
        across = QHBoxLayout(self)
        across.setContentsMargins(12, 10, 12, 12)
        across.setSpacing(10)
        box = QVBoxLayout()
        across.addLayout(box, 1)
        self.guide = ClassGuide()
        self.guide.picked.connect(self._picked)
        self.guide.hide_asked.connect(lambda: self._set_guide(False))
        across.addWidget(self.guide)
        bar = QHBoxLayout()
        self.title = heading("Quality Report")
        bar.addWidget(self.title)
        bar.addStretch(1)
        self.guide_button = button("Class Guide", lambda: self._set_guide(True))
        bar.addWidget(self.guide_button)
        bar.addWidget(button("Export PDF", self.export, primary=True))
        box.addLayout(bar)
        row = QHBoxLayout()
        self.classes: dict[str, QLineEdit] = {}
        self.equals = {}
        for key, name in (("h", "Horizontal"), ("v", "Vertical")):
            label = muted(f"{name} Accuracy Class (cm)")
            label.setWordWrap(False)
            field = self.classes[key] = QLineEdit(placeholderText="Not set")
            field.setFixedWidth(80)
            field.editingFinished.connect(lambda key=key: self._typed(key))
            for widget in (label, field):
                widget.setToolTip(
                    f"The largest {name.lower()} RMSE the job allows, for the ASPRS Accuracy "
                    "Statement.\nThe standard uses centimetres. Leave it empty for no statement.")
            self.equals[key] = muted()
            self.equals[key].setWordWrap(False)
            row.addWidget(label)
            row.addWidget(field)
            row.addWidget(self.equals[key])
            row.addSpacing(16)
        row.addStretch(1)
        box.addLayout(row)
        self.view = QTextBrowser()
        # The report is a printed page, so its paper is always white.
        self.view.setStyleSheet("QTextBrowser { background: white; color: #1f2a22; border: none; }")
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        box.addWidget(self.view, 1)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.close)
        # A short wait, so several changes in a row make one rebuild.
        self._soon = QTimer(self, singleShot=True, interval=300)
        self._soon.timeout.connect(self.rebuild)
        for signal in (state.crs_changed, state.products_changed):
            signal.connect(self._invalidate)
        state.points_changed.connect(self._points_changed)
        state.project_replaced.connect(self._replaced)
        self.resize(780, 860)
        saved = settings().value("report_window")
        if saved:
            self.restoreGeometry(saved)
        hidden = settings().value("class_guide_hidden", False) in (True, "true")
        self.guide.setVisible(not hidden)
        self.guide_button.setVisible(hidden)

    def _set_guide(self, show: bool) -> None:
        """Show or hide the Class Guide, widening the window for it rather than the report
        giving up room."""
        if show == (not self.guide.isHidden()):
            return
        settings().setValue("class_guide_hidden", not show)
        self.guide.setVisible(show)
        self.guide_button.setVisible(not show)
        if not self.isMaximized():
            self.resize(self.width() + (GUIDE_WIDTH + 10) * (1 if show else -1), self.height())
            self._keep_on_screen()

    def _keep_on_screen(self) -> None:
        if self.isMaximized() or self.screen() is None:
            return
        room = self.screen().availableGeometry()
        frame = self.frameGeometry()
        extra = frame.width() - self.width()
        self.resize(min(self.width(), room.width() - extra), self.height())
        x = max(min(self.x(), room.right() - self.width() - extra + 1), room.left())
        self.move(x, self.y())

    def _picked(self, key: str, value: float) -> None:
        self.classes[key].setText(f"{value:g}")
        self._typed(key)

    def open(self, section: str = "") -> None:
        self.setWindowTitle(f"{self.state.project.name} Quality Report")
        self.title.setText(self.windowTitle())
        if self.isMinimized():
            self.showNormal()
        # A window saved before the guide existed is widened once to make room for it.
        if (not self.guide.isHidden() and not self.isVisible() and not self.isMaximized()
                and not settings().value("class_guide_sized")):
            self.resize(self.width() + GUIDE_WIDTH + 10, self.height())
            settings().setValue("class_guide_sized", True)
        self.show()
        self._keep_on_screen()
        self.raise_()
        self.activateWindow()
        self._show_classes()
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

    def _check_points(self) -> list:
        """What the report says about check points beyond the results themselves."""
        return [(p.name, p.role == ROLE_CHECK, p.e, p.n, p.z, p.acc_h, p.acc_v)
                for p in self.state.project.points]

    def _points_changed(self) -> None:
        # Marking photos also lands here, and changes nothing in the report.
        if self._check_points() != self._points:
            self._invalidate()

    def _show_classes(self) -> None:
        unit = self.state.project.crs.unit
        for key, value in asprs.classes(self.state.project).items():
            self.classes[key].setText("" if value is None else f"{value:g}")
            self.equals[key].setText("" if value is None else
                                     f"= {value / 100 / UNITS[unit]:.3f} {unit}")
        self._show_guide()

    def _show_guide(self) -> None:
        self.guide.show_run(asprs.classes(self.state.project), self._run,
                            self.state.project.crs.unit)

    def retheme(self) -> None:
        self._show_guide()

    def _typed(self, key: str) -> None:
        old = asprs.classes(self.state.project)[key]
        text = self.classes[key].text().strip()
        try:
            value = float(text) if text else None
            if value is not None and not 0 < value < 10_000:
                raise ValueError
        except ValueError:
            self.state.message.emit(f"'{text}' isn't a valid accuracy class.")
            value = old
        if value != old:
            asprs.set_class(self.state.project, key, value)
            self.state.set_modified()
            self._invalidate()
        self._show_classes()

    def _invalidate(self) -> None:
        self._stale = True
        if self.isVisible():
            self._soon.start()

    def rebuild(self) -> None:
        if not self._stale:
            return
        at = self.view.verticalScrollBar().value()
        points = self._check_points()
        html = run_task(self, "Building report", lambda p: report_html.render(
            self.state.project, lambda f: p(f, "")))
        if html is not None:
            self._html, self._stale, self._points = html, False, points
            self.view.setHtml(html)
            dense = densereport.read(changes.as_calibrated(self.state.project))  # cached
            self._run = asprs.assess(self.state.project,
                                     None if dense is None else dense.heights)
            self._show_guide()
            self.view.verticalScrollBar().setValue(at)

    def hideEvent(self, event):
        settings().setValue("report_window", self.saveGeometry())
        super().hideEvent(event)

    def export(self) -> None:
        for key in self.classes:
            self._typed(key)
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
