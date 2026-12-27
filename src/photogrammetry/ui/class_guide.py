"""Class Guide: helps pick the ASPRS accuracy classes, beside the Quality Report.

The rules are those of the ASPRS 1990 standard, Class 1, rounded down to half a centimetre.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from photogrammetry.core import asprs
from photogrammetry.core.project import UNITS

from . import theme
from .widgets import heading, muted

WIDTH = 390
# (name, class in cm)
SCALES = (("1\" = 100'", 43), ("1\" = 60'", 25.5), ("1\" = 50'", 21.5), ("1\" = 40'", 17),
          ("1\" = 30'", 12.5), ("1\" = 20'", 8.5), ("1\" = 10'", 4))
CONTOURS = (("5 ft contours", 50), ("2 ft contours", 20), ("1 ft contours", 10),
            ("1 ft contours with spot elevations", 5), ("0.5 ft contours", 5),
            ("0.5 ft contours with spot elevations", 2.5))


def verdict(tested: asprs.Tested | None, cm: float) -> str:
    """How this run stands against a class. Empty without check points."""
    if tested is None:
        return ""
    if tested.survey > cm / 2:
        return "Survey too coarse"
    return "\u2713" if tested.rmse <= cm else "Not met"


def tightest(tested: asprs.Tested) -> float:
    """The smallest class the check points' survey can vouch for, to the next 0.5 cm."""
    return math.ceil(round(tested.survey * 2, 6) * 2) / 2


class ClassGuide(QFrame):
    picked = Signal(str, float)  # "h" or "v", class in cm
    hide_asked = Signal()

    def __init__(self):
        super().__init__(objectName="guide")
        self.setFixedWidth(WIDTH)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(1, 1, 1, 1)
        area = QScrollArea(widgetResizable=True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget(objectName="guideBody")
        area.setWidget(inner)
        outer.addWidget(area)
        box = QVBoxLayout(inner)
        box.setContentsMargins(12, 10, 12, 10)
        box.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(heading("Class Guide"))
        top.addStretch(1)
        hide = QPushButton("Hide \u203a", objectName="flat")
        hide.setCursor(Qt.CursorShape.PointingHandCursor)
        hide.clicked.connect(lambda _=False: self.hide_asked.emit())
        top.addWidget(hide)
        box.addLayout(top)
        box.addWidget(muted("Click a row to use it. If the client or contract names an accuracy, "
                            "enter that instead."))
        self.tables: dict[str, QTableWidget] = {}
        self._rows = {"h": SCALES, "v": CONTOURS}
        self._clicked: dict[str, int] = {}
        for key, title, first in (("h", "Horizontal", "Plan Scale"),
                                  ("v", "Vertical", "Deliverable")):
            box.addWidget(QLabel(f"<b>{title}</b>"))
            table = self.tables[key] = QTableWidget(len(self._rows[key]), 4)
            table.setHorizontalHeaderLabels([first, "cm", "ft", "This Run"])
            table.verticalHeader().hide()
            table.setShowGrid(False)
            table.setWordWrap(True)
            table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            table.setCursor(Qt.CursorShape.PointingHandCursor)
            header = table.horizontalHeader()
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            for column, width in ((1, 46), (2, 54), (3, 92)):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
                table.setColumnWidth(column, width)
            table.cellClicked.connect(lambda row, _, key=key: self._click(key, row))
            box.addWidget(table)
        limit = QFrame(objectName="job")
        inside = QVBoxLayout(limit)
        inside.addWidget(QLabel("<b>Tightest Class Your Survey Supports</b>"))
        self.limit = muted()
        inside.addWidget(self.limit)
        box.addWidget(limit)
        box.addWidget(muted("Contour and scale rules: ASPRS 1990, Class 1. This guide is not "
                            "printed in the PDF."))
        box.addStretch(1)
        self._shown: tuple = ({"h": None, "v": None}, None, "us-ft")

    def _click(self, key: str, row: int) -> None:
        self._clicked[key] = row
        self.picked.emit(key, float(self._rows[key][row][1]))
        self.show_run(*self._shown)  # the same class again only moves the highlight

    def show_run(self, classes: dict, run: asprs.Assessment | None, unit: str) -> None:
        self._shown = (classes, run, unit)
        metric = unit == "m"
        tested = {"h": run.horizontal if run else None,
                  "v": run.vertical if run and not run.stale_cloud else None}
        for key, table in self.tables.items():
            table.horizontalHeaderItem(2).setText("m" if metric else "ft")
            rows = self._rows[key]
            clicked = self._clicked.get(key)
            if clicked is not None and rows[clicked][1] != classes[key]:
                clicked = self._clicked.pop(key) and None
            for r, (name, cm) in enumerate(rows):
                on = cm == classes[key] and clicked in (None, r)
                value = cm / 100 / UNITS[unit]
                words = verdict(tested[key], cm)
                for c, text in enumerate((name, f"{cm:g}",
                                          f"{value:.3f}" if metric else f"{value:.2f}", words)):
                    item = QTableWidgetItem(text)
                    if c:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                              | Qt.AlignmentFlag.AlignVCenter)
                    if on:
                        item.setBackground(QColor(theme.ACCENT))
                        item.setForeground(QColor(theme.HEADER_INK if theme.current not in theme.LIGHT
                                                  else theme.INK))
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
                    elif c == 3 and words:
                        item.setForeground(QColor(theme.tone("#2f7d4a") if words == "\u2713"
                                                  else theme.tone("#96191b")))
                    table.setItem(r, c, item)
        lines = []
        for key, name in (("h", "Horizontal"), ("v", "Vertical")):
            if tested[key] is not None:
                cm = tightest(tested[key])
                value = cm / 100 / UNITS[unit]
                lines.append(f"{name}: {cm:g} cm ({value:.{3 if metric else 2}f} "
                             f"{'m' if metric else 'ft'})")
        lines.append("Twice the survey accuracy of your check points, rounded up."
                     if lines else "Needs check points with results.")
        if run is not None and run.starting:
            lines.append("Your points still have the starting Acc. H and Acc. V. Enter what your "
                         "survey achieved.")
        self.limit.setText("\n".join(lines))
        self._fit()

    def _fit(self) -> None:
        """Each table as tall as its rows, so only the panel scrolls."""
        for table in self.tables.values():
            table.resizeRowsToContents()
            table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                                 + sum(table.rowHeight(r) for r in range(table.rowCount())) + 4)

    def showEvent(self, event):
        super().showEvent(event)
        self._fit()
