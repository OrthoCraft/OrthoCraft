"""Image geolocation, shown before photos are added and on request afterwards.

Works on copies; nothing reaches the project until the dialog is accepted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QDialog, QFileDialog,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from photogrammetry.core import geotags
from photogrammetry.core import photos as photos_mod
from photogrammetry.core.project import Photo, Project

from .crs_dialog import CrsPicker
from .widgets import Card, button, chip, muted, scroll_below_header
from .workers import run_task

# Horizontal and vertical accuracy in metres.
ACCURACY_PRESETS = {"Standard (5 / 10 m)": (5.0, 10.0), "Low (10 / 20 m)": (10.0, 20.0)}
AS_RECORDED, CUSTOM = "From images", "Custom"
COLUMNS = ("Enabled", "Image", "Latitude", "Longitude", "Altitude (m)", "Accuracy H (m)",
           "Accuracy V (m)")
LAT, LON, ALT, ACC_H, ACC_V = 2, 3, 4, 5, 6
EDITABLE = {LAT: "lat", LON: "lon", ALT: "alt", ACC_H: "acc_h", ACC_V: "acc_v"}


class ImagePropertiesDialog(QDialog):
    """Image positions first, then the output coordinate system."""

    def __init__(self, project: Project, photos: list[Photo], parent=None, *,
                 adding: bool):
        super().__init__(parent, objectName="sheet")
        self.project = project
        self.photos = [replace(p) for p in photos]
        self.system = project.crs
        self._recorded = {p.path: (p.acc_h, p.acc_v) for p in photos}
        self.adding = adding
        self.picker: CrsPicker | None = None
        self._pending = None  # system picked before going back a step
        self.setWindowTitle("Add Photos" if adding else "Image Properties")
        self.resize(980, 720)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.title = QLabel(objectName="banner")
        outer.addWidget(self.title)
        box = QVBoxLayout()
        box.setContentsMargins(12, 10, 12, 12)
        outer.addLayout(box, 1)
        self.steps = QStackedWidget()
        self.steps.addWidget(self._properties_page())
        box.addWidget(self.steps, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        self.back = button("Back", self._go_back)
        self.next = button("", self._advance, primary=True)
        for b in (self.back, self.next):
            row.addWidget(b)
        row.addWidget(button("Cancel", self.reject))
        box.addLayout(row)
        self._fill()
        self._show_step(0)

    # Layout --------------------------------------------------------------

    def _properties_page(self) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        geo = Card("Image Geolocation")
        geo.body.addWidget(muted("Coordinate system"))
        geo.body.addWidget(QLabel("WGS 84: latitude, longitude and ellipsoid height in metres"))
        geo.body.addWidget(muted("Geolocation and orientation"))
        row = QHBoxLayout()
        self.count = QLabel()
        row.addWidget(self.count, 1)
        row.addWidget(button("Clear", self._clear))
        row.addWidget(button("From EXIF", self._from_exif))
        row.addWidget(button("From file…", self._from_file))
        row.addWidget(button("To file…", self._to_file))
        geo.body.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Geolocation accuracy:"))
        self.accuracy = QButtonGroup(self)
        recorded = any(h for h, _ in self._recorded.values())
        choices = ([AS_RECORDED] if recorded else []) + [*ACCURACY_PRESETS, CUSTOM]
        for text in choices:
            radio = chip(text)
            radio.setChecked(text == (AS_RECORDED if recorded else CUSTOM))
            self.accuracy.addButton(radio)
            row.addWidget(radio)
        self.accuracy.buttonClicked.connect(lambda b: self._apply_accuracy(b.text()))
        row.addStretch(1)
        geo.body.addLayout(row)
        box.addWidget(geo)

        camera = Card("Camera")
        self.camera = QLabel(wordWrap=True)
        camera.body.addWidget(self.camera)
        box.addWidget(camera)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemChanged.connect(self._edited)
        scroll_below_header(self.table)
        box.addWidget(self.table, 1)
        return page

    def _show_step(self, index: int) -> None:
        self.steps.setCurrentIndex(index)
        self.title.setText("Image Properties" if index == 0
                           else "Select Output Coordinate System")
        self.back.setVisible(index == 1)
        self.next.setText(("Add photos" if self.adding else "OK") if index else "Next")
        self.next.setEnabled(index == 0 or self.picker.is_complete())

    def _go_back(self) -> None:
        if self.picker.is_complete():
            self._pending = self.picker.result_system()
        self._show_step(0)

    def _advance(self) -> None:
        if self.steps.currentIndex() == 0:
            # Rebuilt each time, as the positions decide which zones are offered.
            if self.picker is not None:
                self.steps.removeWidget(self.picker)
                self.picker.deleteLater()
            photos = self.project.photos + self.photos if self.adding else self.photos
            self.picker = CrsPicker(self.project, photos, self._pending)
            self.picker.changed.connect(
                lambda: self.next.setEnabled(self.picker.is_complete()))
            self.steps.addWidget(self.picker)
            self.steps.setCurrentWidget(self.picker)
            self._show_step(1)
        else:
            self.system = self.picker.result_system()
            self.accept()

    # Contents ------------------------------------------------------------

    def _fill(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.photos))
        for row, p in enumerate(self.photos):
            values = ("", p.name, _num(p.lat, 8), _num(p.lon, 8), _num(p.alt, 3),
                      _num(p.acc_h, 3), _num(p.acc_v, 3))
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked if p.enabled
                                       else Qt.CheckState.Unchecked)
                elif col not in EDITABLE:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)
        self._summarise()

    def _summarise(self) -> None:
        located = sum(p.geolocated for p in self.photos)
        mark = "✓" if located == len(self.photos) else "⚠"
        self.count.setText(f"{mark}  Geolocated images: {located} out of {len(self.photos)}")
        oriented = sum(p.yaw is not None for p in self.photos)
        self.count.setToolTip(f"{oriented} images also record the camera's orientation")
        models = Counter((p.camera or "Unknown camera", p.width, p.height, p.focal_mm)
                         for p in self.photos)
        self.camera.setText("\n".join(
            f"{name}, {w} x {h}" + (f", {focal:g} mm" if focal else "")
            + (f"  ({n} images)" if len(models) > 1 else "")
            for (name, w, h, focal), n in models.items()))

    def _edited(self, item) -> None:
        photo, col = self.photos[item.row()], item.column()
        if col == 0:
            photo.enabled = item.checkState() == Qt.CheckState.Checked
            return
        text = item.text().strip()
        try:
            value = float(text) if text else None
            limit = {LAT: 90, LON: 180}.get(col)
            if value is not None and (value != value or (limit and abs(value) > limit)
                                      or (col in (ACC_H, ACC_V) and value <= 0)):
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, self.windowTitle(), f"'{text}' isn't a valid value.")
        else:
            if col in (LAT, LON, ALT) and value != getattr(photo, EDITABLE[col]):
                # The accuracy recorded for the old position says nothing about this one.
                geotags.place(photo, "typed")
                self._recorded[photo.path] = (None, None)
            setattr(photo, EDITABLE[col], value)
            if col in (ACC_H, ACC_V):
                self.accuracy.buttons()[-1].setChecked(True)  # Custom
        self._fill()

    def _apply_accuracy(self, choice: str) -> None:
        if choice == CUSTOM:
            return  # the table cells are editable
        for p in self.photos:
            p.acc_h, p.acc_v = ACCURACY_PRESETS.get(choice) or self._recorded[p.path]
        self._fill()

    def _clear(self) -> None:
        for p in self.photos:
            geotags.reset(p)
            self._recorded[p.path] = (None, None)
        self._fill()

    def _from_exif(self) -> None:
        def work(progress):
            read = []
            for i, p in enumerate(self.photos):
                progress(i / len(self.photos), f"Reading {p.name}")
                try:
                    read.append(replace(photos_mod.read_photo(p.path), enabled=p.enabled))
                except (OSError, ValueError):
                    read.append(p)
            return read

        read = run_task(self, "Reading EXIF", work)
        if read:
            self.photos = read
            self._recorded = {p.path: (p.acc_h, p.acc_v) for p in read}
            choice = self.accuracy.checkedButton()
            self._apply_accuracy(choice.text() if choice else CUSTOM)
            self._fill()

    def _from_file(self) -> None:
        folder = str(Path(self.photos[0].path).parent) if self.photos else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Geolocation from file", folder,
            "Positions (*.csv *.txt *.mrk);;All files (*)")
        if path:
            self.load_geotags(path)

    def load_geotags(self, path: str) -> None:
        try:
            tags, problems = geotags.read(path, self.photos)
        except OSError as exc:
            QMessageBox.critical(self, "Geolocation from file", str(exc))
            return
        accuracy = None
        without = sum(not (t.acc_h and t.acc_v) for t in tags.values())
        if without:
            accuracy = self._ask_accuracy(without, len(tags))
            if accuracy is None:
                return
        source = "mrk" if Path(path).suffix.lower() == ".mrk" else "table"
        geotags.apply(self.photos, tags, source, accuracy)
        self._recorded.update({p.path: (p.acc_h, p.acc_v) for p in self.photos
                               if p.path in tags})
        if tags:  # a preset picked before would hide the accuracy just loaded
            self.accuracy.buttons()[-1].setChecked(True)  # Custom
        self._fill()
        message = f"Positions updated for {len(tags)} of {len(self.photos)} images."
        if problems:
            message += f"\n\n{len(problems)} rows weren't used:\n" + "\n".join(problems[:10])
        loose = sum(t.flag not in (None, photos_mod.RTK_FIXED) for t in tags.values())
        if loose:
            message += (f"\n\n{loose} of them are marked in the file as having no RTK fix, so "
                        "calibration won't hold to them closely.")
        if not tags:
            message += ("\n\nThe file needs columns for image name, latitude, longitude and "
                        "ellipsoid height, or be a DJI .MRK file.")
        QMessageBox.information(self, "Geolocation from file", message)

    def _ask_accuracy(self, without: int, total: int) -> tuple[float, float] | None:
        """How good positions are when their file doesn't say. None: don't load them."""
        dialog = QDialog(self, objectName="sheet")
        dialog.setWindowTitle("Position Accuracy")
        box = QVBoxLayout(dialog)
        box.addWidget(QLabel(f"The file gives no accuracy for {without} of its {total} positions. "
                             "Enter what your PPK software reported, in metres.", wordWrap=True))
        fields = []
        for text, value in (("Horizontal Accuracy (m)", "0.03"), ("Vertical Accuracy (m)", "0.05")):
            row = QHBoxLayout()
            row.addWidget(QLabel(text), 1)
            field = QLineEdit(value)
            field.setFixedWidth(90)
            row.addWidget(field)
            box.addLayout(row)
            fields.append(field)
        problem = QLabel("Both need to be numbers above zero.")
        problem.setProperty("tone", "bad")
        problem.hide()
        box.addWidget(problem)
        found = []

        def accept():
            try:
                values = [float(f.text()) for f in fields]
            except ValueError:
                values = [0.0]
            if all(0 < v < 1000 for v in values):
                found.extend(values)
                dialog.accept()
            problem.show()

        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(button("Cancel", dialog.reject))
        row.addWidget(button("Load Positions", accept, primary=True))
        box.addLayout(row)
        dialog.exec()
        return tuple(found) if found else None

    def _to_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Geolocation to file", "geolocation.csv",
                                              "CSV (*.csv)")
        if path:
            try:
                geotags.write(path, self.photos)
            except OSError as exc:
                QMessageBox.critical(self, "Geolocation to file", str(exc))

def _num(value, decimals) -> str:
    return "" if value is None else f"{value:.{decimals}f}"
