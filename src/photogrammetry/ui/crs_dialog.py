"""Choose the output (and ground control) coordinate system."""

from __future__ import annotations

from pathlib import Path
from statistics import median

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QVBoxLayout, QWidget)

from photogrammetry.core import crs
from photogrammetry.core.project import UNIT_LABELS, CoordinateSystem, Project

from .widgets import Card, ChipRow, button, chip, muted

LOCAL, AUTO, KNOWN = "local", "auto", "known"
SPCS, UTM = "State Plane", "UTM"


class CrsPicker(QWidget):
    """Known system, auto-detected UTM or arbitrary, with a unit.

    A new project starts on a known system in US survey feet. `current` is the
    choice to show when it differs from the project's.
    """

    changed = Signal()

    def __init__(self, project: Project, photos=None, current: CoordinateSystem | None = None):
        super().__init__()
        # Something already stored in this project, or picked a moment ago, is kept.
        settled = current is not None or bool(project.photos or project.points
                                              or project.features)
        current = current or project.crs
        fixes = [p for p in (project.photos if photos is None else photos) if p.geolocated]
        self._near = ((median(p.lon for p in fixes), median(p.lat for p in fixes))
                      if fixes else None)
        self._auto = crs.utm_epsg(*self._near) if fixes else None
        self._unit_chosen = settled or not current.is_local
        self._epsg = crs.definition(current)  # a code, or the WKT of a loaded .prj
        # Systems outside the State Plane and UTM lists: (code or WKT, name, unit)
        self._others: list = []
        if current.wkt or (current.epsg and crs.find(current.epsg) is None):
            self._others = [(self._epsg, current.name, crs.native_unit(self._epsg))]

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        units = Card("Unit")
        self.unit = ChipRow((("US survey foot", "us-ft"), ("International foot", "ft"),
                             ("Metre", "m")))
        self.unit.setCurrentIndex(self.unit.findData(current.unit if self._unit_chosen
                                                     else "us-ft"))
        units.body.addWidget(self.unit, 0, Qt.AlignmentFlag.AlignHCenter)
        box.addWidget(units)

        system = Card("Coordinate System")
        name = crs.projected(self._auto).name if self._auto else "needs photos with GPS"
        self.known = chip("Known Coordinate System")
        self.auto = chip(f"Auto Detected: {name}")
        self.auto.setEnabled(self._auto is not None)
        self.local = chip("Arbitrary")
        row = QHBoxLayout()
        row.addStretch(1)
        group = QButtonGroup(self)
        for b in (self.known, self.auto, self.local):
            group.addButton(b)
            row.addWidget(b)
        row.addStretch(1)
        system.body.addLayout(row)

        search = QHBoxLayout()
        self.kind = ChipRow(((SPCS, SPCS), (UTM, UTM)))
        search.addWidget(self.kind)
        self.search = QLineEdit(placeholderText="Search by name, or type any EPSG code")
        search.addWidget(self.search, 1)
        self.load = button("Load .prj\u2026", self._load_prj)
        search.addWidget(self.load)
        system.body.addLayout(search)
        self.hint = muted()
        system.body.addWidget(self.hint)
        self.zones = QListWidget()
        self.zones.setMinimumHeight(140)
        system.body.addWidget(self.zones, 1)
        box.addWidget(system, 1)

        datum = Card()
        row = QHBoxLayout()
        row.addWidget(QLabel("Vertical Datum"))
        self.vertical = QComboBox()
        self.vertical.addItems(crs.VERTICAL_DATUMS)
        self.vertical.setCurrentText(crs.ORTHOMETRIC if current.is_local else current.vertical)
        row.addWidget(self.vertical, 1)
        datum.body.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Geoid"))
        self.geoid = QComboBox()
        self.geoid.setToolTip("GPS heights are above the ellipsoid. A geoid is taken off the photo "
                              "heights, so they're close to level heights and the model doesn't "
                              "lean with the geoid. Held control still sets the final height.")
        row.addWidget(self.geoid, 1)
        self.add_geoid = button("Import\u2026", self._import_geoid)
        row.addWidget(self.add_geoid)
        datum.body.addLayout(row)
        self._list_geoids(current.geoid)
        box.addWidget(datum)

        if not current.is_local:
            entry = crs.find(current.epsg) if current.epsg else None
            if entry:
                self.kind.setCurrentText(entry.group)
            (self.known if entry or self._others else self.auto).setChecked(True)
        elif settled:
            self.local.setChecked(True)
        else:
            self.known.setChecked(True)

        for b in (self.local, self.auto, self.known):
            b.toggled.connect(lambda on: on and self._mode_changed())
        self.kind.currentIndexChanged.connect(lambda _: self._fill())
        self.search.textChanged.connect(lambda _: self._fill())
        self.zones.currentItemChanged.connect(lambda *_: self._picked())
        self.unit.picked.connect(self._unit_picked)
        self.unit.currentIndexChanged.connect(lambda _: self._describe())
        self._mode_changed()

    def mode(self) -> str:
        return LOCAL if self.local.isChecked() else AUTO if self.auto.isChecked() else KNOWN

    def _unit_picked(self, _index) -> None:
        self._unit_chosen = True

    def _suggest_unit(self) -> None:
        """A sensible unit until the user picks one."""
        if self._unit_chosen or self.mode() == LOCAL:
            return
        if self.mode() == AUTO or self.kind.currentText() == UTM:
            unit = "m"
        else:
            item = self.zones.currentItem()
            native = item.data(Qt.ItemDataRole.UserRole)[1] if item else "m"
            unit = "us-ft" if native == "m" else native
        self.unit.setCurrentIndex(self.unit.findData(unit))

    def _mode_changed(self) -> None:
        known = self.mode() == KNOWN
        for w in (self.kind, self.search, self.load, self.zones):
            w.setEnabled(known)
        self.vertical.setEnabled(self.mode() != LOCAL)
        self.geoid.setEnabled(self.mode() != LOCAL)
        self.add_geoid.setEnabled(self.mode() != LOCAL)
        self._fill()

    def _fill(self) -> None:
        self.zones.blockSignals(True)
        self.zones.clear()
        if self.mode() == KNOWN:
            entries = [c for c in crs.catalogue() if c.group == self.kind.currentText()]
            near = [c for c in entries if self._near and c.covers(*self._near)]
            words = self.search.text().lower().split()
            shown = list(near or entries)
            shown += [c for c in entries if c.epsg == self._epsg and c not in shown]
            rows = [(c.epsg, c.name, c.unit) for c in shown]
            typed = self.search.text().strip().lower().removeprefix("epsg:").strip()
            if typed.isdigit() and 1024 <= int(typed) <= 999999:
                # Any code at all, whether or not it is in a list.
                if int(typed) not in (c.epsg for c in shown):
                    try:
                        rows.insert(0, crs.from_code(int(typed)))
                    except ValueError:
                        pass
                words = [typed]
            rows = self._others + [r for r in rows if r[0] not in (o[0] for o in self._others)]
            for code, name, unit in rows:
                where = f"EPSG:{code}" if isinstance(code, int) else "from .prj"
                text = f"{name}  ({where}, {UNIT_LABELS[unit]})"
                if all(w in text.lower() for w in words):
                    item = QListWidgetItem(text)
                    item.setData(Qt.ItemDataRole.UserRole, (code, unit))
                    self.zones.addItem(item)
                    if code == self._epsg:
                        self.zones.setCurrentItem(item)
        self.zones.blockSignals(False)
        self._picked()

    def _load_prj(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Coordinate System", "",
                                              "Projection files (*.prj *.wkt);;All files (*)")
        if path:
            self.load_prj(path)

    def load_prj(self, path) -> None:
        try:
            code, name, unit = crs.from_prj(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Load .prj", str(exc))
            return
        self._others = [(code, name, unit)] + [o for o in self._others if o[0] != code]
        self._epsg = code
        self.search.clear()
        self._fill()
        if not self._unit_chosen:
            self.unit.setCurrentIndex(self.unit.findData(unit))

    def _list_geoids(self, chosen: str) -> None:
        self.geoid.clear()
        self.geoid.addItem("None", "")
        for name, (covers, _) in crs.GEOIDS.items():
            self.geoid.addItem(f"{name} ({covers})", name)
        for path in crs.imported_geoids():
            self.geoid.addItem(path.stem, str(path))
        if chosen and self.geoid.findData(chosen) < 0:  # its file has gone: keep the choice
            self.geoid.addItem(f"{Path(chosen).stem} (file missing)", chosen)
        self.geoid.setCurrentIndex(self.geoid.findData(chosen))

    def _import_geoid(self) -> None:
        kinds = " ".join(f"*{t}" for t in crs.GEOID_TYPES)
        path, _ = QFileDialog.getOpenFileName(self, "Import Geoid", "", f"Geoid grids ({kinds})")
        if not path:
            return
        try:
            kept = crs.import_geoid(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Import Geoid", str(exc))
            return
        self._list_geoids(kept)

    def _picked(self) -> None:
        item = self.zones.currentItem()
        if item:
            self._epsg = item.data(Qt.ItemDataRole.UserRole)[0]
        self._suggest_unit()
        self._describe()
        self.changed.emit()

    def _describe(self) -> None:
        unit = UNIT_LABELS[self.unit.currentData()].lower()
        if self.mode() == LOCAL:
            text = "Coordinates from your own control, with no tie to a map datum."
        elif self.mode() == AUTO:
            text = f"Coordinates will be in {unit}."
        else:
            text = ("Showing zones that cover your photos. " if self._near else
                    "Add geolocated photos to narrow this list. ")
            text += f"Coordinates will be in {unit}."
            if not self.zones.currentItem():
                text += " Pick a zone to continue."
        self.hint.setText(text)

    def is_complete(self) -> bool:
        return self.mode() != KNOWN or self.zones.currentItem() is not None

    def result_system(self) -> CoordinateSystem:
        unit = self.unit.currentData()
        if self.mode() == LOCAL:
            return CoordinateSystem(unit=unit)
        epsg = self._auto
        if self.mode() == KNOWN:
            epsg = self.zones.currentItem().data(Qt.ItemDataRole.UserRole)[0]
        made = crs.projected(epsg, self.vertical.currentText(), unit)
        if made.vertical != "Ellipsoid height":
            made.geoid = self.geoid.currentData()
        return made


class CrsDialog(QDialog):
    def __init__(self, project: Project, parent=None, photos=None):
        super().__init__(parent, objectName="sheet")
        self.setWindowTitle("Coordinate System")
        self.resize(720, 700)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(QLabel("Select Output Coordinate System", objectName="banner"))
        box = QVBoxLayout()
        box.setContentsMargins(12, 10, 12, 12)
        outer.addLayout(box, 1)
        self.picker = CrsPicker(project, photos)
        box.addWidget(self.picker, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        ok = button("OK", self.accept, primary=True)
        row.addWidget(ok)
        row.addWidget(button("Cancel", self.reject))
        box.addLayout(row)
        self.picker.changed.connect(lambda: ok.setEnabled(self.picker.is_complete()))
        ok.setEnabled(self.picker.is_complete())

    def result_system(self) -> CoordinateSystem:
        return self.picker.result_system()
