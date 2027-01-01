"""The Measure panel beside the orthomosaic and the 3D View: area and volume inside outlines.

The views pass clicks in and draw the outlines; the outlines are kept in the project."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QVBoxLayout, QWidget)

from ..core import volume
from . import theme
from .state import AppState
from .cloud_view import MARGIN, round_off
from .widgets import Card, button, muted

KEY = "measurements"  # in the project's settings
WIDTH, DOCKED_WIDTH = 260, 330


class MeasurePanel(Card):
    """A card beside the map, or, given a view, floating over its top right corner."""

    changed = Signal()  # outlines or the one picked: draw them again
    dismissed = Signal()
    floating = False  # Qt sends events before __init__ has set it

    def __init__(self, state: AppState, over: QWidget | None = None):
        super().__init__("Measure")
        self.floating = over is not None
        if self.floating:
            self.setParent(over)
            # The viewer paints straight to the screen: only a window of its own shows over it.
            self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.body.setContentsMargins(12, 8, 12, 12)
            self.body.setSpacing(6)
        self.state = state
        self.corners: list = []  # [e, n, z or None] of the outline being drawn
        self._figures: dict = {}
        self.setFixedWidth(WIDTH if self.floating else DOCKED_WIDTH)

        hint = muted("Click around the ground or pile, then click the first point or press Enter. "
                     "Backspace removes a point.")
        hint.setWordWrap(True)
        self.body.addWidget(hint)
        self.list = QListWidget()
        if self.floating:
            self.list.setFixedHeight(84)
        self.list.setToolTip("Double-click a name to change it.")
        self.list.currentRowChanged.connect(lambda _: self._picked())
        self.list.itemChanged.connect(self._renamed)
        self.body.addWidget(self.list, 1)

        row = QHBoxLayout()
        row.addWidget(QLabel("Volume Base"))
        self.base = QComboBox()
        for title, key in volume.BASES:
            self.base.addItem(title, key)
        self.base.setToolTip("What the volume is measured from.\nGround at the Edges: a surface "
                             "stretched across the outline from the ground along it.")
        self.base.currentIndexChanged.connect(lambda _: self._base_changed())
        row.addWidget(self.base, 1)
        self.body.addLayout(row)
        self.level = QLineEdit(placeholderText="Elevation")
        self.level.editingFinished.connect(self._base_changed)
        self.level.hide()
        self.body.addWidget(self.level)

        self.figures = QLabel(wordWrap=True)
        self.figures.setTextFormat(Qt.TextFormat.RichText)
        self.figures.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.figures)

        row = QHBoxLayout()
        delete = button("Delete", self.delete)
        delete.setObjectName("danger")
        row.addWidget(delete)
        row.addWidget(button("Export CSV…", self.export))
        row.addStretch(1)
        row.addWidget(button("Done", self.dismissed.emit))
        self.body.addLayout(row)

        state.project_replaced.connect(self.reset)
        state.products_changed.connect(self._show_figures)
        self.hide()

    # The card ----------------------------------------------------------------

    def place(self) -> None:
        """Floating: keep to the top right corner."""
        if not self.floating:
            return
        self.body.activate()
        height = self.body.totalHeightForWidth(WIDTH)
        self.resize(WIDTH, height if height > 0 else self.sizeHint().height())
        self.move(max(self.parentWidget().width() - WIDTH - MARGIN, 0), MARGIN)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.floating:
            round_off(self)

    def paintEvent(self, event):
        if not self.floating:
            super().paintEvent(event)
            return
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.setBrush(QColor(theme.CARD))
        qp.setPen(QColor(theme.BORDER))
        qp.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12, 12)

    def event(self, event):
        if not self.floating:
            return super().event(event)
        if event.type() == QEvent.Type.LayoutRequest and not self.isHidden():
            self.place()
        # Clicks, keys and the wheel on the card must not reach the viewer underneath.
        if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                            QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove,
                            QEvent.Type.Wheel, QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            event.accept()
            return True
        return super().event(event)

    # The outlines ----------------------------------------------------------

    def saved(self) -> list[dict]:
        return self.state.project.settings.get(KEY, [])

    def picked(self) -> int:
        return self.list.currentRow()

    def reset(self) -> None:
        self.corners, self._figures = [], {}
        self.refill()

    def open(self) -> None:
        self.corners = []
        self.refill(self.picked())
        self.show()
        self.place()
        self.raise_()

    def refill(self, select: int = -1) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for m in self.saved():
            item = QListWidgetItem(m["name"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            self.list.addItem(item)
        count = self.list.count()
        self.list.setCurrentRow(select if 0 <= select < count else count - 1)
        self.list.blockSignals(False)
        self._picked()

    def add_corner(self, e: float, n: float, z: float | None = None) -> None:
        self.corners.append([float(e), float(n), None if z is None else float(z)])
        self.changed.emit()

    def finish(self) -> None:
        """Close the outline being drawn and keep it."""
        if len(self.corners) < 3:
            return
        outlines = self.state.project.settings.setdefault(KEY, [])
        number = len(outlines) + 1
        while any(m["name"] == f"Area {number}" for m in outlines):
            number += 1
        outlines.append({"name": f"Area {number}", "outline": self.corners,
                         "base": self.base.currentData(), "level": self._level()})
        self.corners = []
        self.state.set_modified()
        self.refill(len(outlines) - 1)

    def step_back(self) -> None:
        if self.corners:
            self.corners.pop()
            self.changed.emit()

    def escape(self) -> None:
        if self.corners:
            self.corners = []
            self.changed.emit()
        else:
            self.dismissed.emit()

    def delete(self) -> None:
        row = self.picked()
        if not 0 <= row < len(self.saved()):
            return
        name = self.saved()[row]["name"]
        Button = QMessageBox.StandardButton
        if QMessageBox.question(self, "Delete Measurement", f"Delete {name}?",
                                Button.Yes | Button.Cancel, Button.Cancel) != Button.Yes:
            return
        del self.saved()[row]
        self.state.set_modified()
        self.refill(row)

    def _renamed(self, item) -> None:
        row, name = self.list.row(item), item.text().strip()
        if name:
            self.saved()[row]["name"] = name
            self.state.set_modified()
        self.refill(row)

    # Figures ---------------------------------------------------------------

    def _level(self) -> float:
        try:
            return float(self.level.text().replace(",", ""))
        except ValueError:
            return 0.0

    def _picked(self) -> None:
        row = self.picked()
        if 0 <= row < len(self.saved()):
            m = self.saved()[row]
            self.base.blockSignals(True)
            self.base.setCurrentIndex(max(self.base.findData(m["base"]), 0))
            self.base.blockSignals(False)
            self.level.setText(f"{m['level']:.2f}")
        self.level.setVisible(self.base.currentData() == volume.BASE_LEVEL)
        self._show_figures()
        self.changed.emit()

    def _base_changed(self) -> None:
        row, base = self.picked(), self.base.currentData()
        self.level.setVisible(base == volume.BASE_LEVEL)
        if 0 <= row < len(self.saved()):
            m = self.saved()[row]
            if base == volume.BASE_LEVEL and m["base"] != base and not m["level"]:
                low = self.measured(m).low  # start from the ground, not from zero
                self.level.setText("" if low is None else f"{low:.2f}")
            if (m["base"], m["level"]) != (base, self._level()):
                m["base"], m["level"] = base, self._level()
                self.state.set_modified()
        self._show_figures()

    def measured(self, m: dict) -> volume.Measure:
        dsm = self.state.project.products.dsm
        dsm = dsm if dsm and Path(dsm).exists() else ""
        key = (repr(m["outline"]), m["base"], m["level"], dsm,
               Path(dsm).stat().st_mtime if dsm else 0)
        if key not in self._figures:
            # A very large outline is read in full and can take a while.
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self._figures[key] = volume.measure(dsm, m["outline"], m["base"], m["level"])
            except (RuntimeError, ValueError, OSError, MemoryError) as exc:
                area, around = volume.flat_area(m["outline"])
                self._figures[key] = volume.Measure(area, around, why=str(exc))
            finally:
                QApplication.restoreOverrideCursor()
        return self._figures[key]

    def _show_figures(self) -> None:
        row = self.picked()
        if not 0 <= row < len(self.saved()):
            self.figures.setText("")
            return
        unit = self.state.project.crs.unit
        area_unit, _, large, volume_unit, size = volume.units(unit)
        m = self.measured(self.saved()[row])
        lines = [("Area", f"{m.area:,.1f} {area_unit}"),
                 ("", f"{volume.large_area(m.area, unit):,.3f} {large}"),
                 ("Perimeter", f"{m.perimeter:,.1f} {unit}")]
        if m.surface is not None:
            lines.append(("Surface Area", f"{m.surface:,.1f} {area_unit}"))
        if m.cut is not None:
            lines += [("Above Base (cut)", f"{m.cut / size:,.1f} {volume_unit}"),
                      ("Below Base (fill)", f"{m.fill / size:,.1f} {volume_unit}"),
                      ("Net", f"<b>{m.net / size:,.1f} {volume_unit}</b>"),
                      ("Base Elevation", f"{m.low:,.2f}" if m.low == m.high else
                       f"{m.low:,.2f} to {m.high:,.2f}")]
        text = "".join(f"<tr><td>{a}&nbsp;&nbsp;</td><td align='right'>{b}</td></tr>"
                       for a, b in lines)
        text = f"<table width='100%'>{text}</table>"
        if m.why:
            text += f"<p>{m.why}</p>"
        elif m.missing > 0.005:
            text += (f"<p>⚠ The Surface Model has no heights for {m.missing:.0%} of this "
                     "outline, which the volumes leave out.</p>")
        self.figures.setText(text)

    def export(self) -> None:
        if not self.saved():
            QMessageBox.information(self, "Export Measurements", "Nothing is measured yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Measurements", "measurements.csv",
                                              "CSV (*.csv)")
        if not path:
            return
        titles = {key: title for title, key in volume.BASES}
        rows = [(m["name"], titles.get(m["base"], m["base"]), self.measured(m))
                for m in self.saved()]
        try:
            volume.export_csv(path, rows, self.state.project.crs.unit)
        except OSError as exc:
            QMessageBox.critical(self, "Export Measurements", str(exc))
            return
        self.state.message.emit(f"Exported {len(rows)} measurements to {Path(path).name}")
