"""Photo import, the image list and camera positions."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImageReader, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QSplitter, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from photogrammetry.core import photos as photos_mod
from photogrammetry.core import quality

from . import theme
from .image_properties import ImagePropertiesDialog
from .map_view import MapView
from .photo_viewer import PhotoViewer
from .state import AppState
from .widgets import Card, button, chip, muted, scroll_below_header
from .workers import run_task

COLUMNS = ("Image", "Quality", "Latitude", "Longitude", "Altitude (m)", "Yaw", "Pitch", "Accuracy H/V (m)",
           "Camera")
QUALITY = COLUMNS.index("Quality")


def thumbnail(path: str, size: QSize) -> QPixmap:
    reader = QImageReader(path)
    full = reader.size()
    if full.isValid():
        reader.setScaledSize(full.scaled(size, Qt.AspectRatioMode.KeepAspectRatio))
    return QPixmap.fromImageReader(reader)


class PhotosPage(QWidget):
    next_requested = Signal()

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self._toggling = False
        self._guided = False  # a new project that hasn't moved on from photos yet
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        toolbar = Card()
        toolbar.body.setContentsMargins(16, 12, 16, 12)
        bar = QHBoxLayout()
        bar.addWidget(button("Add Photos", self.add_files, primary=True))
        bar.addWidget(button("Add Folder", self.add_folder))
        bar.addWidget(button("Relink Photos", self.relink))
        remove = button("Remove Selected", self.remove_selected)
        remove.setObjectName("danger")
        bar.addWidget(remove)
        bar.addWidget(button("Image Properties", self.edit_properties))
        bar.addWidget(button("Check Quality", self.check_quality))
        self.flagged_only = chip("Flagged Only")
        self.flagged_only.toggled.connect(lambda _: self._filter())
        self.flagged_only.hide()
        bar.addWidget(self.flagged_only)
        self.next = button("Next", self.next_requested.emit)
        self.next.setObjectName("next")
        self.next.hide()
        bar.addWidget(self.next)
        self.summary = muted()
        self.summary.setWordWrap(False)
        bar.addWidget(self.summary, 1, Qt.AlignmentFlag.AlignRight)
        toolbar.body.addLayout(bar)
        box.addWidget(toolbar)

        images = Card()
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        scroll_below_header(self.table)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._selected)
        self.table.itemChanged.connect(self._checked)
        images.body.addWidget(self.table, 1)
        self.drop_hint = muted("Drop photos or a folder here, or click Add Photos")
        self.drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        QVBoxLayout(self.table.viewport()).addWidget(self.drop_hint)

        right = QSplitter(Qt.Orientation.Vertical)
        positions = Card("Camera Positions")
        self.map = MapView(state, linework=False, photos=True, basemap=True)
        self.map.show_points = False
        self.map.photo_clicked.connect(self.table.selectRow)
        self.map.photo_double_clicked.connect(
            lambda i: self.view_photo(i, self._dot_area(i)))
        self.map.photos_boxed.connect(self.toggle_photos)
        self.table.cellDoubleClicked.connect(
            lambda row, _col: self.view_photo(row, self._row_area(row)))
        positions.body.addWidget(self.map, 1)
        row = QHBoxLayout()
        satellite = chip("Satellite")
        satellite.setChecked(True)
        satellite.toggled.connect(self.map.set_imagery)
        row.addWidget(satellite)
        hint = muted("Shift+drag a box to turn photos off or on.")
        row.addWidget(hint, 1)
        positions.body.addLayout(row)
        viewer = Card("Preview")
        self.preview = QLabel("Select a photo to preview it",
                              alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(150)
        self.preview.setToolTip("Double-click for a full view")
        self.preview.mouseDoubleClickEvent = lambda _event: self.view_photo(
            None, self._preview_area())
        viewer.body.addWidget(self.preview, 1)
        right.addWidget(positions)
        right.addWidget(viewer)
        right.setSizes([480, 320])

        split = QSplitter()
        split.addWidget(images)
        split.addWidget(right)
        split.setSizes([800, 520])
        box.addWidget(split, 1)

        for signal in (state.project_replaced, state.photos_changed, state.crs_changed):
            signal.connect(self._changed)
        state.project_replaced.connect(self.map.fit)
        self.refresh()

    def _changed(self) -> None:
        if self._toggling:
            self._summarise()  # the table already shows it; don't rebuild under the click
        else:
            self.refresh()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange:
            self._show_hint()

    def _show_hint(self) -> None:
        # Dropping only works with a project open, which is when the page is enabled.
        self.drop_hint.setVisible(self.isEnabled() and not self.state.project.photos)

    def retheme(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        photos = self.state.project.photos
        self.table.blockSignals(True)
        self.table.setRowCount(len(photos))
        for row, p in enumerate(photos):
            values = (p.name, p.quality, _num(p.lat, 7), _num(p.lon, 7), _num(p.alt, 2), _num(p.yaw, 1),
                      _num(p.pitch, 1), f"{p.acc_h:.3f} / {p.acc_v:.3f}" if p.acc_h else "",
                      p.camera)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked if p.enabled
                                       else Qt.CheckState.Unchecked)
                    item.setToolTip(p.path)
                if col == QUALITY and value not in ("", "OK"):
                    item.setForeground(QColor(theme.tone("#b03a2a")))
                    item.setBackground(QColor(theme.tone("#fbe0da")))
                self.table.setItem(row, col, item)
        self.table.setColumnHidden(QUALITY, not any(p.quality for p in photos))
        self.table.resizeColumnsToContents()
        # The round toggle is wider than the sizing allows for; don't cut names short.
        self.table.setColumnWidth(0, self.table.columnWidth(0) + 16)
        self.table.blockSignals(False)
        self._show_hint()
        self.map.placeholder = ("These photos have no GPS positions." if photos else
                                "Camera positions appear here once photos with GPS are added.")
        self._summarise()
        self._filter()
        self.map.refresh()

    def _filter(self) -> None:
        only = self.flagged_only.isChecked()
        for row, p in enumerate(self.state.project.photos):
            self.table.setRowHidden(row, only and p.quality in ("", "OK"))

    def _summarise(self) -> None:
        photos = self.state.project.photos
        used = sum(p.enabled for p in photos)
        located = sum(p.geolocated for p in photos)
        text = f"{len(photos)} photos, {used} in use, {located} with GPS"
        flagged = sum(p.quality not in ("", "OK") for p in photos)
        if any(p.quality for p in photos):
            text += f", {flagged} flagged"
        lost = len(photos_mod.missing(photos))
        if lost:
            text += f", {lost} missing"
        self.summary.setText(text)
        self.flagged_only.setVisible(flagged > 0)
        if not flagged:
            self.flagged_only.setChecked(False)
        self.next.setVisible(self._guided and bool(photos))

    def set_guided(self, guided: bool) -> None:
        self._guided = guided
        self._summarise()

    def _selected(self) -> None:
        row = self.table.currentRow()
        if not 0 <= row < len(self.state.project.photos):
            return
        photo = self.state.project.photos[row]
        self.map.highlight_photo = row
        self.map.update()
        pix = thumbnail(photo.path, self.preview.size())
        if pix.isNull():
            self.preview.setText(f"Can't open {photo.path}")
        else:
            self.preview.setPixmap(pix)

    def _checked(self, item) -> None:
        if item.column() == 0:
            photo = self.state.project.photos[item.row()]
            enabled = item.checkState() == Qt.CheckState.Checked
            if photo.enabled != enabled:
                photo.enabled = enabled
                self._toggled()

    def _toggled(self) -> None:
        self._toggling = True
        try:
            self.state.touch(self.state.photos_changed)
        finally:
            self._toggling = False

    def toggle_photos(self, indices) -> None:
        """Turn a group off, or back on if all of it is already off."""
        photos = self.state.project.photos
        enabled = not any(photos[i].enabled for i in indices)
        self.table.blockSignals(True)
        for i in indices:
            photos[i].enabled = enabled
            self.table.item(i, 0).setCheckState(Qt.CheckState.Checked if enabled
                                                else Qt.CheckState.Unchecked)
        self.table.blockSignals(False)
        self._toggled()

    def view_photo(self, index: int | None = None, origin: QRect | None = None) -> None:
        index = self.table.currentRow() if index is None else index
        if not 0 <= index < len(self.state.project.photos):
            return
        photo = self.state.project.photos[index]
        # The side preview stands in while the full photo is read.
        stand_in = self.preview.pixmap() if index == self.table.currentRow() else None
        viewer = PhotoViewer(self.window(), photo.path, origin, stand_in)
        viewer.set_note("" if photo.quality in ("", "OK") else photo.quality)
        viewer.step.connect(lambda by: self._step_viewer(viewer, by))

    def _step_viewer(self, viewer: PhotoViewer, by: int) -> None:
        """Move to the next or previous row that is showing."""
        row = self.table.currentRow() + by
        while 0 <= row < self.table.rowCount() and self.table.isRowHidden(row):
            row += by
        if not 0 <= row < self.table.rowCount():
            return
        self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row, 0))
        photo = self.state.project.photos[row]
        viewer.show_photo(photo.path, self._row_area(row),
                          "" if photo.quality in ("", "OK") else photo.quality)

    def check_quality(self) -> None:
        photos = self.state.project.photos
        if not photos:
            QMessageBox.information(self, "Check Quality", "Add photos first.")
            return

        def work(progress):
            def one(p):
                try:
                    return quality.measure(p.path)
                except (OSError, ValueError):
                    return None

            found = []
            with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
                for i, m in enumerate(pool.map(one, photos)):
                    progress(i / len(photos), f"Checking {photos[i].name}")
                    found.append(m)
            return found

        measures = run_task(self, "Checking photo quality", work)
        if measures is None:
            return
        # Each photo is compared with those taken just before and after it.
        order = sorted(range(len(photos)), key=lambda i: (photos[i].timestamp, photos[i].name))
        for i, label in zip(order, quality.judge([measures[i] for i in order])):
            photos[i].quality = label
        self.state.touch(self.state.photos_changed)
        flagged = sum(p.quality not in ("", "OK") for p in photos)
        unread = sum(m is None for m in measures)
        message = (f"{flagged} of {len(photos)} photos flagged. Open them to decide; "
                   "nothing has been turned off." if flagged else
                   f"No soft or badly exposed photos found among {len(photos) - unread}.")
        if unread:
            message += f"\n\n{unread} couldn't be read."
        QMessageBox.information(self, "Check Quality", message)

    def relink(self) -> None:
        project = self.state.project
        lost = photos_mod.missing(project.photos)
        if not lost:
            QMessageBox.information(self, "Relink Photos", "All photos are where they should be.")
            return
        folder = QFileDialog.getExistingDirectory(
            self, f"Folder now holding the {len(lost)} missing photos")
        if not folder:
            return
        found, left = photos_mod.relink(project.photos, project.points, folder)
        if found:
            self.state.touch(self.state.photos_changed)
        QMessageBox.information(
            self, "Relink Photos",
            f"Relinked {found} photos." + (f" {left} are still missing." if left else ""))

    # Where the full view grows from, in window coordinates.

    def _area(self, widget: QWidget, rect: QRect) -> QRect:
        return QRect(widget.mapTo(self.window(), rect.topLeft()), rect.size())

    def _row_area(self, row: int) -> QRect:
        rect = self.table.visualItemRect(self.table.item(row, 0))
        rect.setRight(self.table.viewport().width())
        return self._area(self.table.viewport(), rect)

    def _preview_area(self) -> QRect:
        pix = self.preview.pixmap()
        rect = QRect(QPoint(0, 0), pix.size() if not pix.isNull() else self.preview.size())
        rect.moveCenter(self.preview.rect().center())
        return self._area(self.preview, rect)

    def _dot_area(self, index: int) -> QRect:
        at = self.map.to_screen(*self.map._positions[index][:2]).toPoint()
        return self._area(self.map, QRect(at - QPoint(8, 6), QSize(16, 12)))

    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add photos", "",
                                                "Photos (*.jpg *.jpeg *.tif *.tiff)")
        self.import_photos(paths)

    def add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add a folder of photos")
        if folder:
            found = photos_mod.find_photos(folder)
            if found:
                self.import_photos(found)
            else:
                QMessageBox.information(self, "Add folder", "No JPEG or TIFF files in that folder.")

    def import_photos(self, paths) -> None:
        have = {Path(p.path).resolve() for p in self.state.project.photos}
        todo = [p for p in (Path(x).resolve() for x in paths) if p not in have]
        if not todo:
            return

        def work(progress):
            read, failed = [], []
            for i, path in enumerate(todo):
                progress(i / len(todo), f"Reading {path.name}")
                try:
                    read.append(photos_mod.read_photo(path))
                except (OSError, ValueError) as exc:
                    failed.append(f"{path.name}: {exc}")
            return read, failed

        result = run_task(self, "Importing photos", work)
        if result is None:
            return
        read, failed = result
        if failed:
            QMessageBox.warning(self, "Import Photos",
                                f"{len(failed)} files couldn't be read:\n" + "\n".join(failed[:15]))
        if read:
            dialog = ImagePropertiesDialog(self.state.project, read, self, adding=True)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.apply(self.state.project.photos + dialog.photos,
                           self._confirmed(dialog.system))

    def edit_properties(self) -> None:
        if not self.state.project.photos:
            QMessageBox.information(self, "Image Properties", "Add photos first.")
            return
        dialog = ImagePropertiesDialog(self.state.project, self.state.project.photos, self,
                                       adding=False)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply(dialog.photos, self._confirmed(dialog.system))

    def _confirmed(self, system):
        """The new system, or the old one if stored numbers would change meaning."""
        project = self.state.project
        if system != project.crs and (project.points or project.features
                                      or project.results.cameras):
            if QMessageBox.question(
                    self, "Change Coordinate System",
                    "Existing points, linework and products are not converted; their numbers "
                    f"will be read as {system.name}. Change anyway?"
            ) != QMessageBox.StandardButton.Yes:
                return project.crs
        return system

    def apply(self, photos, system) -> None:
        project = self.state.project
        changed = system != project.crs
        project.photos, project.crs = list(photos), system
        if changed:
            self.state.touch(self.state.crs_changed)
        self.state.touch(self.state.photos_changed)
        self.map.fit()

    def remove_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not rows:
            return
        photos = self.state.project.photos
        Button = QMessageBox.StandardButton
        if QMessageBox.question(
                self, "Remove Photos",
                f"Remove {len(rows)} photo{'s' if len(rows) > 1 else ''} from the project? "
                "The files on disk are not deleted.",
                Button.Yes | Button.Cancel, Button.Cancel) != Button.Yes:
            return
        gone = {photos[r].path for r in rows}
        self.state.project.photos = [p for i, p in enumerate(photos) if i not in rows]
        for point in self.state.project.points:
            point.marks = {k: v for k, v in point.marks.items() if k not in gone}
            point.auto = [k for k in point.auto if k not in gone]
            point.compare = {k: v for k, v in point.compare.items() if k not in gone}
        self.table.clearSelection()
        self.map.highlight_photo = None
        self.state.touch(self.state.photos_changed)


def _num(value, decimals) -> str:
    return "" if value is None else f"{value:.{decimals}f}"
