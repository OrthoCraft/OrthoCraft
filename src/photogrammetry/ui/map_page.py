"""Orthomosaic / surface model page."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMessageBox, QVBoxLayout, QWidget

from photogrammetry.core import crs as crs_mod, tone
from photogrammetry.core.raster import Raster

from .color_panel import TITLE, ColorPanel
from .export_window import ExportWindow
from .local_panel import LocalPanel
from .map_view import MapView
from .mosaic_panel import MosaicPanel
from .state import AppState
from .widgets import Card, ChipRow, button, chip

LAYERS = (("Orthomosaic", "orthomosaic"), ("Surface model (DSM)", "dsm"),
          ("Sparse DSM", "sparse_dsm"))


class MapPage(QWidget):
    cursor_moved = Signal(str)

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        card = Card()
        row = QHBoxLayout()  # the view, then the Linework panel
        row.addWidget(card, 1)
        box.addLayout(row)
        self.row = row
        self.dock = None
        bar = QHBoxLayout()
        self.source = ChipRow(LAYERS)
        self.source.currentIndexChanged.connect(lambda _: self.reload())
        bar.addWidget(self.source)
        bar.addStretch(1)
        self.color_button = chip(TITLE)
        bar.addWidget(self.color_button)
        self.edit_button = chip("Edit Mosaic")
        self.edit_button.setToolTip("Redraw part of the orthomosaic from a photo you pick.")
        bar.addWidget(self.edit_button)
        self.local_button = chip("Local Coordinates")
        self.local_button.setAutoExclusive(False)
        self.local_button.setCheckable(True)
        self.local_button.setToolTip("Save copies of this job in your own coordinates.")
        bar.addWidget(self.local_button)
        self.linework_slot = QHBoxLayout()
        bar.addLayout(self.linework_slot)
        bar.addWidget(button("Open GeoTIFF…", self._open))
        self.export_button = button("Export…", self.export)
        self.export_button.setToolTip("Save this layer as a GeoTIFF with your own settings.")
        bar.addWidget(self.export_button)
        self.export_window: ExportWindow | None = None
        fit = button("Fit", lambda: self.map.fit())
        bar.addWidget(fit)
        card.body.addLayout(bar)
        self.map = MapView(state)
        self.map.cursor_moved.connect(self.cursor_moved)
        self._add_bounds_buttons()
        self._lighting: tone.Lighting | None = None
        self.map.show_points = True
        self.color = ColorPanel(state, self._color_source)
        self.color.hide()
        self.color_button.toggled.connect(self.color.setVisible)
        self.map.tone = self._tone
        # Sliders report every step; redraw once they settle for a moment.
        self._redraw = QTimer(self, singleShot=True, interval=60)
        self._redraw.timeout.connect(self.map.retone)
        self.color.changed.connect(self._redraw.start)
        middle = QHBoxLayout()
        middle.addWidget(self.map, 1)
        middle.addWidget(self.color)
        self.editor = MosaicPanel(state, self.map)
        self.editor.hide()
        middle.addWidget(self.editor)
        self.local = LocalPanel(state, self.map)
        self.local.hide()
        row.addWidget(self.local)  # its own card beside the view, as Linework is
        self.edit_button.toggled.connect(self._edit)
        self.local_button.toggled.connect(self._local)
        for other in (self.color_button, self.edit_button):  # they share the right side
            other.toggled.connect(lambda on: on and self.local_button.setChecked(False))
        card.body.addLayout(middle, 1)
        state.project_replaced.connect(self.reload)
        state.products_changed.connect(self.reload)
        state.release_files.connect(self._release)
        self.reload()

    def _edit(self, on: bool) -> None:
        if on and not self.editor.open():
            self.edit_button.setChecked(False)
            return
        if not on:
            self.editor.close_mosaic()
        self.map.set_outlining(on)
        self.editor.setVisible(on)

    def _local(self, on: bool) -> None:
        if on:
            self.color_button.setChecked(False)
            self.edit_button.setChecked(False)
            self.local.load()
        else:
            self.local.close_window()
        self.map.set_locating(on)
        self.local.setVisible(on)
        if self.dock is not None:
            self.dock.apply()  # the Linework panel makes way

    @property
    def card_open(self) -> bool:
        """Something else has the space the Linework panel uses."""
        return self.local_button.isChecked()

    def close_card(self) -> bool:
        self.local_button.setChecked(False)
        return True

    # Export bounds ----------------------------------------------------------

    def _add_bounds_buttons(self) -> None:
        """Buttons in the map's top right corner. The box is its own thing, not the AOI."""
        corner = QHBoxLayout(self.map)
        corner.setContentsMargins(10, 10, 10, 10)
        corner.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)
        self.bounds_button = chip("Draw Export Bounds")
        self.bounds_button.setAutoExclusive(False)
        self.bounds_button.setCheckable(True)
        self.bounds_button.setToolTip(
            "Click points around the area, then double-click, press Enter or click the first\n"
            "point to close it. Or drag a box. Export and Save as Local use it.\n"
            "Backspace removes a point, Esc cancels. The AOI is not changed.")
        self.bounds_button.clicked.connect(self._draw_bounds)
        self.clear_bounds_button = button("Clear Bounds", lambda: self._set_bounds(None))
        for b in (self.bounds_button, self.clear_bounds_button):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Esc still reaches the map
            corner.addWidget(b)
        self.map.cropped.connect(self._drawn)

    def _draw_bounds(self, on: bool) -> None:
        self.map.set_cropping(on)
        if on:
            self.state.message.emit("Click points and double-click to close, or drag a box. "
                                    "Esc cancels.")

    def _drawn(self, box) -> None:
        self.map.set_cropping(False)
        self.bounds_button.setChecked(False)
        if box is not None:
            self._set_bounds([[float(e), float(n)] for e, n in box])

    def _set_bounds(self, box) -> None:
        settings = self.state.project.settings
        if box is None:
            settings.pop("export_bounds", None)
        else:
            settings["export_bounds"] = box
        self.state.set_modified()
        self.clear_bounds_button.setVisible(box is not None)
        self.map.update()

    def export(self) -> None:
        path = getattr(self.state.project.products, self.source.currentData())
        if not path or not Path(path).exists():
            return
        self._close_export()
        try:
            self.export_window = ExportWindow(self.state, self.map, path,
                                              self.source.currentText(), self)
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "Export GeoTIFF", str(exc))
            return
        self.export_window.show()  # not modal, so a box can be drawn on the map

    def _close_export(self) -> None:
        if self.export_window is not None:
            self.export_window.reject()
            self.map.cropped.disconnect(self.export_window._boxed)
            self.export_window.deleteLater()
            self.export_window = None

    def _release(self) -> None:
        self.edit_button.setChecked(False)
        self.map.set_raster(None)

    def reload(self) -> None:
        self.edit_button.setChecked(False)
        self._close_export()  # it was about the layer being left
        path = getattr(self.state.project.products, self.source.currentData())
        self.map.placeholder = (f"No {self.source.currentText().lower()} yet. "
                                "Process the photos or open a GeoTIFF.")
        raster = None
        if self.state.rewriting:
            self.map.placeholder = "Being remade. It will show when processing finishes."
        elif path and Path(path).exists():
            try:
                raster = Raster(path)
            except (RuntimeError, ValueError) as exc:
                self.state.message.emit(str(exc))
        self._lighting = None
        if raster is not None and not raster.is_elevation:
            got = raster.read_rgba(768)
            self._lighting = tone.Lighting(*got) if got else None
        imagery = self._lighting is not None
        self.color_button.setEnabled(imagery)
        self.color.setVisible(imagery and self.color_button.isChecked())
        self.map.set_raster(raster)
        self.export_button.setEnabled(raster is not None)
        self.map.set_cropping(False)
        self.bounds_button.setChecked(False)
        self.bounds_button.setVisible(raster is not None)
        self.clear_bounds_button.setVisible(
            raster is not None and "export_bounds" in self.state.project.settings)
        placeable = imagery and self.source.currentData() == "orthomosaic"
        self.local_button.setEnabled(placeable)
        if not placeable:
            self.local_button.setChecked(False)
        self.edit_button.setEnabled(
            imagery and self.source.currentData() == "orthomosaic"
            and self.state.project.results.model is not None)
        if self.dock is not None:
            self.dock.apply()

    def showEvent(self, event):
        super().showEvent(event)
        if self.dock is not None:
            self.dock.apply()

    def _tone(self, rgba, extent):
        return tone.adjust(rgba, extent, self.color.adjustments, self._lighting)

    def _color_source(self):
        if self._lighting is None:
            return None, None
        return getattr(self.state.project.products, self.source.currentData()), self._lighting

    def _open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open GeoTIFF", "", "GeoTIFF (*.tif *.tiff)")
        if not path:
            return
        try:
            raster = Raster(path)
        except (RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "Open GeoTIFF", str(exc))
            return
        epsg = self.state.project.crs.epsg
        if epsg and raster.epsg == epsg and crs_mod.native_unit(epsg) != self.state.project.crs.unit:
            QMessageBox.warning(
                self, "Open GeoTIFF",
                f"That file is in the zone's own unit, {crs_mod.native_unit(epsg)}, but the "
                f"project uses {self.state.project.crs.unit}.")
            return
        if epsg and raster.epsg and raster.epsg != epsg:
            QMessageBox.warning(
                self, "Open GeoTIFF",
                f"That file is in EPSG:{raster.epsg} but the project uses EPSG:{epsg}. "
                "Choose a file in the project's system.")
            return
        key = self.source.currentData()
        # A single-band file is elevation, not imagery, and the other way round.
        if raster.is_elevation != (key != "orthomosaic"):
            key = "dsm" if raster.is_elevation else "orthomosaic"
        setattr(self.state.project.products, key, path)
        self.source.setCurrentIndex(self.source.findData(key))
        self.state.touch(self.state.products_changed)
