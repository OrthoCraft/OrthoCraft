"""Local Coordinates: locate a local point file on the orthomosaic and save moved copies."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton,
                               QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from photogrammetry.core import classes
from photogrammetry.core import densereport, gcp, localshift
from photogrammetry.core.heights import CloudHeights
from photogrammetry.core.project import UNIT_LABELS

from .export_window import ExportWindow
from .map_view import MapView
from .state import AppState
from .widgets import Card, ChipRow, OnOff, button, chip, muted, rule
from .workers import run_task

SCALES = (("Off", "off"), ("From Points", "fit"), ("Typed", "typed"))
PART_NAMES = {"orthomosaic": "Orthomosaic", "cloud": "Dense Cloud", "linework": "Linework"}
SMALL = "padding-left:7px; padding-right:7px; min-width:0px; font-size:8.5pt"


class LocalPanel(QWidget):
    """A card beside the view, laid out like the Linework one."""

    def __init__(self, state: AppState, view: MapView):
        super().__init__()
        self.state, self.view = state, view
        self.window_ = None
        self._heights: tuple[str, CloudHeights] | None = None
        self.shift: localshift.Shift | None = None
        self.window_: ExportWindow | None = None
        self.setFixedWidth(330)
        card = Card("Local Coordinates")
        column = card.body
        column.setSpacing(6)
        column.addWidget(muted("Import your local points, then click each one on the orthomosaic."))
        load = button("Import Local Points…", self._import)
        load.setToolTip("A PNEZD or PENZD file in the project's units.")
        column.addWidget(load)

        self.table = QTableWidget(0, 3)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setToolTip("Pick a point, then click it on the orthomosaic. "
                              "Right-click a point to clear it.")
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        self.table.itemSelectionChanged.connect(self._marks)
        self.table.setMinimumHeight(120)
        column.addWidget(self.table, 1)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        column.addLayout(grid)
        self.rotate, self.scale, self.heights = OnOff(), ChipRow(SCALES), OnOff()
        self.factor = QLineEdit("1.0")
        self.factor.setFixedWidth(120)
        self.factor_label = QLabel("Factor")
        for row, (name, control, tip) in enumerate((
                ("Rotation", self.rotate,
                 "Turns the job to match the local points. Needs two located points."),
                ("Scale", self.scale,
                 "<b>Off:</b> distances stay as they are.<br><b>From Points:</b> fitted to the "
                 "located points. Needs two.<br><b>Typed:</b> your own factor, such as grid to "
                 "ground."),
                (self.factor_label, self.factor,
                 "Distances are multiplied by this. If you have a combined factor, enter 1 "
                 "divided by it."),
                ("Shift Heights", self.heights,
                 "Moves elevations by the average difference at the located points."))):
            label = name if isinstance(name, QLabel) else QLabel(name)
            label.setToolTip(tip)
            control.setToolTip(tip)
            grid.addWidget(label, row, 0)
            grid.addWidget(control, row, 1, Qt.AlignmentFlag.AlignRight)

        column.addWidget(rule())
        numbers = QGridLayout()
        numbers.setColumnStretch(1, 1)
        column.addLayout(numbers)
        self.numbers = {}
        for row, name in enumerate(("North", "East", "Up", "Rotation", "Scale")):
            numbers.addWidget(muted(name), row, 0)
            self.numbers[name] = QLabel()
            numbers.addWidget(self.numbers[name], row, 1, Qt.AlignmentFlag.AlignRight)
        column.addWidget(rule())
        column.addWidget(QLabel("<b>Save Copies Of</b>"))
        line = QHBoxLayout()
        column.addLayout(line)
        self.parts: dict[str, QPushButton] = {}
        for key, title in PART_NAMES.items():
            b = self.parts[key] = chip(title)
            b.setAutoExclusive(False)
            b.setCheckable(True)
            b.setStyleSheet(SMALL)
            b.clicked.connect(self._changed)
            line.addWidget(b)
        for b in self.scale.findChildren(QPushButton):
            b.setStyleSheet(SMALL)
        self.note = muted()
        column.addWidget(self.note)
        self.save_button = button("Save as Local", self._save, primary=True)
        self.save_button.setToolTip("Writes moved copies to a folder you pick. "
                                    "The originals are not changed.")

        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(card)
        # Save stays in view however far the card is scrolled.
        stack = QVBoxLayout(self)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.addWidget(area, 1)
        stack.addWidget(self.save_button)

        for control in (self.rotate, self.scale, self.heights):
            control.picked.connect(lambda _: self._changed())
        self.factor.textEdited.connect(lambda _: self._changed())
        view.located.connect(self._located)
        state.project_replaced.connect(self._replaced)
        self.load()

    # What is kept in the project -----------------------------------------

    @property
    def saved(self) -> dict:
        return self.state.project.settings.get(localshift.SETTING) or {}

    def _replaced(self) -> None:
        self._heights = None
        self.load()

    def load(self) -> None:
        self.close_window()
        kept = self.saved
        self.points = [list(p) for p in kept.get("points", [])]  # name, e, n, z
        self.marked = {k: list(v) for k, v in kept.get("marks", {}).items()}
        self.rotate.setChecked(kept.get("rotate", True))
        self.scale.setCurrentIndex(self.scale.findData(kept.get("scale", "off")))
        self.factor.setText(kept.get("factor", "1.0"))
        self.heights.setChecked(kept.get("heights", True))
        chosen = kept.get("parts", list(localshift.PARTS))
        for key, b in self.parts.items():
            b.setChecked(key in chosen)
        self._fill(self._next(0))

    def _keep(self) -> None:
        self.close_window()
        self.state.project.settings[localshift.SETTING] = {
            "points": self.points, "marks": self.marked, "rotate": self.rotate.isChecked(),
            "scale": self.scale.currentData(), "factor": self.factor.text(),
            "heights": self.heights.isChecked(),
            "parts": [k for k, b in self.parts.items() if b.isChecked()]}
        self.state.set_modified()

    def _changed(self) -> None:
        self._keep()
        self._fill(self.table.currentRow())

    # Points ---------------------------------------------------------------

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Local Points", "",
                                              "Point files (*.csv *.txt *.pts);;All files (*)")
        if not path:
            return
        rows = gcp.read_rows(path)
        order = gcp.header_order(rows[0]) if rows else None
        if rows and order is None:
            ask = QMessageBox(self)
            ask.setWindowTitle("Import Local Points")
            ask.setText("Which order are the columns in?")
            first = ask.addButton("PNEZD", QMessageBox.ButtonRole.AcceptRole)
            second = ask.addButton("PENZD", QMessageBox.ButtonRole.AcceptRole)
            ask.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            ask.exec()
            if ask.clickedButton() not in (first, second):
                return
            order = list(gcp.ORDERS.values())[ask.clickedButton() is second]
        self.use_points(rows, order, Path(path).name)

    def use_points(self, rows, order, name: str) -> None:
        points, unread = gcp.parse(rows, order) if rows else ([], [])
        if not points:
            QMessageBox.warning(self, "Import Local Points",
                                f"No points could be read from {name}."
                                + (f"\n{unread[0]}" if unread else ""))
            return
        self.points = [[p.name, p.e, p.n, p.z] for p in points]
        # A location stays with its point's name, so a corrected file keeps the clicks.
        self.marked = {k: v for k, v in self.marked.items() if any(k == p[0] for p in points)}
        self._keep()
        self._fill(self._next(0))
        if unread:
            QMessageBox.information(self, "Import Local Points",
                                    f"{len(unread)} rows were skipped.\n{unread[0]}")

    def _next(self, start: int) -> int:
        """The first point from start on that isn't located, going round; -1 if none."""
        count = len(self.points)
        return next((i % count for i in range(start, start + count)
                     if self.points[i % count][0] not in self.marked), -1)

    def _height(self, e: float, n: float) -> float | None:
        cloud = densereport.cloud_of(self.state.project)
        if cloud is None:
            return self.state.elevation(e, n)
        stamp = classes.version(cloud)
        if self._heights is None or self._heights[0] != stamp:
            found = self.state.heights or run_task(
                self, "Reading the dense cloud for elevations",
                lambda p: CloudHeights(cloud, self.state.project.crs.unit, lambda f: p(f, "")))
            if found is None:
                return None
            self._heights = stamp, found
        return self._heights[1].sample(e, n)

    def _located(self, e: float, n: float) -> None:
        row = self.table.currentRow()
        if not 0 <= row < len(self.points):
            self.state.message.emit("Import your local points, then pick one in the list.")
            return
        self.marked[self.points[row][0]] = [e, n, self._height(e, n)]
        self._keep()
        after = self._next(row + 1)
        self._fill(after if after >= 0 else row)

    def _menu(self, at) -> None:
        row = self.table.rowAt(at.y())
        if row < 0 or self.points[row][0] not in self.marked:
            return
        menu = QMenu(self)
        clear = menu.addAction("Clear Location")
        if menu.exec(self.table.viewport().mapToGlobal(at)) is clear:
            self.clear(row)

    def clear(self, row: int) -> None:
        self.marked.pop(self.points[row][0], None)
        self._keep()
        self._fill(row)

    # Working it out -------------------------------------------------------

    def pairs(self) -> tuple[list[str], list]:
        names = [p[0] for p in self.points if p[0] in self.marked]
        local = {p[0]: p[1:4] for p in self.points}
        return names, [(tuple(self.marked[k]), tuple(local[k])) for k in names]

    def _solve(self) -> tuple[localshift.Shift | None, str]:
        names, pairs = self.pairs()
        if not pairs:
            return None, ""
        typed = self.scale.currentData() == "typed"
        try:
            factor = float(self.factor.text()) if typed else 1.0
        except ValueError:
            return None, "The factor isn't a number."
        try:
            shift = localshift.solve(pairs, self.rotate.isChecked(), self.scale.currentData(),
                                     factor, self.heights.isChecked())
        except ValueError as exc:
            return None, str(exc)
        notes = []
        if len(pairs) == 1 and (self.rotate.isChecked() or self.scale.currentData() == "fit"):
            notes.append("Locate a second point for rotation or scale.")
        if self.heights.isChecked() and all(p[2] is None for p, _ in pairs):
            notes.append("No heights at the located points, so elevations stay.")
        return shift, " ".join(notes)

    def _fill(self, row: int) -> None:
        unit, d = self.state.project.crs.unit, self.state.project.crs.decimals
        short = "m" if unit == "m" else "ft"
        self.factor.setVisible(self.scale.currentData() == "typed")
        self.factor_label.setVisible(self.scale.currentData() == "typed")
        self.shift, note = self._solve()
        names, pairs = self.pairs()
        off = dict(zip(names, localshift.misses(self.shift, pairs))) if self.shift else {}
        self.table.blockSignals(True)
        self.table.setHorizontalHeaderLabels(["Point", "Located", f"Off By ({short})"])
        self.table.setRowCount(len(self.points))
        for r, (name, *_) in enumerate(self.points):
            plan, height = off.get(name, (None, None))
            values = (name, "Yes" if name in self.marked else "No",
                      "" if plan is None else f"{plan:.{d}f}")
            tip = "" if height is None else f"Height off by {height:+.{d}f} {short}"
            for c, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(tip)
                self.table.setItem(r, c, item)
        if 0 <= row < len(self.points):
            self.table.selectRow(row)
        else:
            self.table.clearSelection()
            self.table.setCurrentCell(-1, -1)
        self.table.blockSignals(False)

        s = self.shift
        for name, text in (("North", s and f"{s.north:+,.{d}f} {short}"),
                           ("East", s and f"{s.east:+,.{d}f} {short}"),
                           ("Up", s and f"{s.up:+,.{d}f} {short}"),
                           ("Rotation", s and localshift.angle_text(s.turn)),
                           ("Scale", s and f"{s.scale:.8f}")):
            self.numbers[name].setText(text or "—")
        there = localshift.names(self.state.project, ".")
        for key, b in self.parts.items():
            b.setEnabled(key in there)
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self.save_button.setEnabled(bool(s and self._targets(".")))
        self._marks()

    def _marks(self) -> None:
        row = self.table.currentRow()
        picked = self.points[row][0] if 0 <= row < len(self.points) else None
        self.view.local_marks = [(k, v[0], v[1], k == picked) for k, v in self.marked.items()]
        self.view.update()

    # Saving ---------------------------------------------------------------

    def _targets(self, folder) -> dict:
        return {k: v for k, v in localshift.names(self.state.project, folder).items()
                if self.parts[k].isChecked()}

    def _save(self) -> None:
        if self.shift is None:
            return
        self.close_window()
        if "orthomosaic" not in self._targets("."):
            self._pick_folder()
            return
        # The orthomosaic has choices of its own: the same window as Export.
        self.window_ = ExportWindow(self.state, self.view, self.state.project.products.orthomosaic,
                                    "Orthomosaic", self, shift=self.shift, save=self._pick_folder)
        self.window_.show()

    def close_window(self) -> None:
        if self.window_ is not None:
            self.window_.reject()
            self.view.cropped.disconnect(self.window_._boxed)
            self.window_.deleteLater()
            self.window_ = None

    def _pick_folder(self, options=None, area=None, polygon=None) -> list[Path] | None:
        start = str(self.state.path.parent) if self.state.path else ""
        folder = QFileDialog.getExistingDirectory(self, "Save as Local", start)
        picture = None if options is None else (options, area, polygon)
        return self.save_to(folder, picture) if folder else None

    def save_to(self, folder: str, picture=None) -> list[Path] | None:
        targets = self._targets(folder)
        there = [p.name for p in targets.values() if p.exists()]
        if there and QMessageBox.question(
                self, "Save as Local", "Replace these files?\n" + "\n".join(there)
        ) != QMessageBox.StandardButton.Yes:
            return None
        names, pairs = self.pairs()
        rows = [(k, *m) for k, m in zip(names, localshift.misses(self.shift, pairs))]
        written = run_task(self, "Save as Local",
                           lambda progress: localshift.save(self.state.project, targets,
                                                            self.shift, rows, progress, picture),
                           cancellable=True)
        if written:
            self.state.message.emit(f"Saved {len(written)} files to {folder}")
        return written
