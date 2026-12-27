"""Preview a point file before it goes into the project."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from statistics import median

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from photogrammetry.core import crs as crs_mod
from photogrammetry.core import gcp
from photogrammetry.core.project import UNIT_LABELS, UNITS, GroundPoint, Project

from . import theme
from .widgets import ChipRow, button, muted, scroll_below_header

FAR = 5000  # metres from the photos before a point is called suspicious


class ImportPointsDialog(QDialog):
    def __init__(self, project: Project, path: str, rows: list[list[str]], parent=None):
        super().__init__(parent, objectName="sheet")
        self.project, self.rows = project, rows
        self.setWindowTitle("Import Points")
        self.resize(820, 620)
        self.header = gcp.header_order(rows[0])
        cs = project.crs
        positions = [p for p in (crs_mod.photo_position(x, cs) for x in project.photos) if p]
        self._flight = ((median(p[0] for p in positions), median(p[1] for p in positions))
                        if positions else None)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(QLabel("Import Points", objectName="banner"))
        box = QVBoxLayout()
        box.setContentsMargins(16, 12, 16, 12)
        outer.addLayout(box, 1)
        box.addWidget(muted(f"{Path(path).name}, shown in {cs.name}, {UNIT_LABELS[cs.unit]}"))

        choices = QHBoxLayout()
        self.order = ChipRow(tuple((key.split()[0], key) for key in gcp.ORDERS))
        if self.header is None:
            choices.addWidget(QLabel("Column Order"))
            choices.addSpacing(8)
            choices.addWidget(self.order)
            choices.addSpacing(20)
        self.unit = ChipRow((("US survey foot", "us-ft"), ("International foot", "ft"),
                             ("Metre", "m")))
        choices.addWidget(QLabel("Units In File"))
        choices.addSpacing(8)
        choices.addWidget(self.unit)
        choices.addStretch(1)
        box.addLayout(choices)

        self.table = QTableWidget(0, 6)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.setHorizontalHeaderLabels(
            ["Point", "Northing", "Easting", "Elevation", "Description", "Check"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        scroll_below_header(self.table)
        box.addWidget(self.table, 1)
        self.note = muted()
        box.addWidget(self.note)

        row = QHBoxLayout()
        row.addStretch(1)
        self.ok = button("Import", self.accept, primary=True)
        row.addWidget(self.ok)
        row.addWidget(button("Cancel", self.reject))
        box.addLayout(row)

        self.unit.setCurrentIndex(self.unit.findData(self._likely_unit()))
        self.order.currentIndexChanged.connect(lambda _: self._reorder())
        self.unit.currentIndexChanged.connect(lambda _: self._fill())
        self._fill()

    def _parsed(self) -> tuple[list[GroundPoint], list[str]]:
        return gcp.parse(self.rows, self.header or gcp.ORDERS[self.order.currentData()])

    def points(self, unit: str | None = None) -> list[GroundPoint]:
        """The file's points converted into project units."""
        k = UNITS[unit or self.unit.currentData()] / UNITS[self.project.crs.unit]
        return [replace(p, e=p.e * k, n=p.n * k, z=p.z * k) for p in self._parsed()[0]]

    def _problem(self, p: GroundPoint) -> str | None:
        cs = self.project.crs
        found = crs_mod.point_area_problem(cs, p.e, p.n)
        if found:
            return found[0].upper() + found[1:]
        if self._flight and math.dist(self._flight, (p.e, p.n)) * UNITS[cs.unit] > FAR:
            return "Far from the photos"
        return None

    def _likely_unit(self) -> str:
        """The project's unit, unless another puts clearly more points in place."""
        own = self.project.crs.unit
        units = [own] + [u for u in ("us-ft", "m", "ft") if u != own]
        return min(units, key=lambda u: sum(self._problem(p) is not None for p in self.points(u)))

    def _reorder(self) -> None:
        self.unit.setCurrentIndex(self.unit.findData(self._likely_unit()))
        self._fill()

    def _fill(self) -> None:
        cs = self.project.crs
        points, unread = self.points(), self._parsed()[1]
        have = {p.name for p in self.project.points}
        self.table.setRowCount(len(points))
        wrong = 0
        for row, p in enumerate(points):
            problem = self._problem(p)
            wrong += problem is not None
            check = problem or ("Updates existing point" if p.name in have else "OK")
            values = (p.name, f"{p.n:,.{cs.decimals}f}", f"{p.e:,.{cs.decimals}f}",
                      f"{p.z:,.{cs.decimals}f}", p.description, check)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col in (1, 2, 3):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                if col == 5 and problem:
                    item.setForeground(QColor(theme.tone("#8c3024")))
                    item.setBackground(QColor(theme.tone("#fbe0da")))
                self.table.setItem(row, col, item)
        notes = []
        if self.unit.currentData() != cs.unit:
            notes.append(f"Converting from {UNIT_LABELS[self.unit.currentData()].lower()}.")
        if wrong:
            notes.append(f"{wrong} points look out of place. Check the units and column order.")
        if unread:
            notes.append(f"{len(unread)} rows can't be read and will be skipped. " + unread[0])
        self.note.setText(" ".join(notes))
        self.ok.setEnabled(bool(points))
        self.ok.setText(f"Import {len(points)} Points")
