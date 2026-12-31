"""Orthomosaic / surface model page."""

from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QVBoxLayout,
                               QWidget)

from photogrammetry.core import crs as crs_mod, tone
from photogrammetry.core.preview import preview_is_current
from photogrammetry.core.raster import Raster

from .color_panel import TITLE, ColorPanel
from .export_window import ExportWindow
from .local_panel import LocalPanel
from .map_view import MapView, to_qimage
from .measure_panel import MeasurePanel
from .mosaic_panel import MosaicPanel
from .state import AppState
from .widgets import Card, ChipRow, button, chip

LAYERS = (("Orthomosaic", "orthomosaic"), ("Surface model (DSM)", "dsm"),
          ("Ground model (DTM)", "dtm"), ("Sparse DSM", "sparse_dsm"))


def _cloud_picture(path: str, width: int = 1800):
    """The sparse cloud seen from above, in colour: (QImage, extent)."""
    with laspy.open(path) as reader:
        points = reader.read()
    x, y = np.asarray(points.x), np.asarray(points.y)
    # A stray tie point far away must not shrink the site to a dot.
    (w, e), (s, n) = (np.percentile(v, (0.2, 99.8)) for v in (x, y))
    scale = width / max(e - w, 1e-6)
    height = max(int((n - s) * scale), 1)
    keep = (x >= w) & (x < e) & (y > s) & (y <= n)
    col = ((x[keep] - w) * scale).astype(int)
    row = np.minimum(((n - y[keep]) * scale).astype(int), height - 1)
    colour = np.column_stack([points.red, points.green, points.blue])[keep]
    if colour.size and colour.max() > 255:
        colour = colour >> 8
    rgba = np.zeros((height, width, 4), np.uint8)
    for dy in range(5):
        for dx in range(5):  # each point a small square, so the ground reads as ground
            r, c = np.minimum(row + dy, height - 1), np.minimum(col + dx, width - 1)
            rgba[r, c, :3], rgba[r, c, 3] = colour, 255
    return to_qimage(rgba), (w, e, s, n)


def layer_path(products, key: str) -> str:
    """The file a layer shows. The ground model has no entry of its own: it is the dtm.tif
    beside the surface model, unless that one is left from an earlier run."""
    if key != "dtm":
        return getattr(products, key)
    if not products.dsm:
        return ""
    surface = Path(products.dsm)
    ground = surface.with_name("dtm.tif")
    if (not ground.exists() or not surface.exists()
            or ground.stat().st_mtime < surface.stat().st_mtime - 60):
        return ""
    return str(ground)


class MapPage(QWidget):
    cursor_moved = Signal(str)
    back_requested = Signal()  # done drawing the area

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
        self.measure_button = chip("Measure")
        self.measure_button.setAutoExclusive(False)
        self.measure_button.setToolTip("Area and volume inside an outline you draw.")
        bar.addWidget(self.measure_button)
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
        self.drawing = False  # outlining the processing area, sent here by Draw Area
        self.banner = QFrame(objectName="changes")
        banner = QHBoxLayout(self.banner)
        self.banner_text = QLabel(wordWrap=True)
        banner.addWidget(self.banner_text, 1)
        banner.addWidget(button("Back to Dense Point Cloud", self.back_requested.emit, primary=True))
        self.banner.hide()
        card.body.addWidget(self.banner)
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
        self.measure = MeasurePanel(state)
        self.measure.changed.connect(self.map.update)
        self.measure.dismissed.connect(lambda: self.measure_button.setChecked(False))
        middle.addWidget(self.measure)
        self.measure_button.toggled.connect(self._measure)
        self.local = LocalPanel(state, self.map)
        self.local.hide()
        row.addWidget(self.local)  # its own card beside the view, as Linework is
        self.edit_button.toggled.connect(self._edit)
        self.map.dismissed.connect(lambda: self.edit_button.setChecked(False))
        self.local_button.toggled.connect(self._local)
        for other in (self.color_button, self.edit_button):  # they share the right side
            other.toggled.connect(lambda on: on and self.local_button.setChecked(False))
        for other in (self.color_button, self.edit_button, self.local_button, self.bounds_button):
            other.toggled.connect(lambda on: on and self.measure_button.setChecked(False))
        card.body.addLayout(middle, 1)
        state.project_replaced.connect(self.reload)
        state.products_changed.connect(self.reload)
        state.release_files.connect(self._release)
        state.features_changed.connect(self._say)
        self._outlines = 0  # how many there were when drawing began
        self._kind = ""  # what the picture being drawn on is
        self.reload()

    # Drawing the processing area ---------------------------------------------

    def start_area(self) -> None:
        self.drawing = True
        self._outlines = self._count()
        self.source.setCurrentIndex(self.source.findData("orthomosaic"))
        self.reload()

    def stop_area(self) -> None:
        if self.drawing:
            self.drawing = False
            self.reload()

    def _count(self) -> int:
        layer = self.state.active_layer
        return sum(f.layer == layer for f in self.state.project.features)

    def _backdrop(self) -> None:
        """The best picture to draw on when there is no orthomosaic yet."""
        project = self.state.project
        self._kind = ""
        if preview_is_current(project):
            try:
                raster = Raster(project.products.preview)
                w, s, e, n = raster.bounds
                self.map.set_backdrop(raster.bounds, to_qimage(raster.read_rgba(2048)[0]))
                self._kind = "Low-Resolution Preview, for Drawing the Area"
                return
            except (RuntimeError, ValueError, TypeError) as exc:
                self.state.message.emit(str(exc))
        path = project.products.sparse
        if path and Path(path).exists():
            image, (w, e, s, n) = _cloud_picture(path)
            self.map.set_backdrop((w, s, e, n), image)
            self._kind = "Sparse Point Cloud from Above, for Drawing the Area"
            return
        cs = project.crs
        places = [] if cs.is_local else [crs_mod.photo_position(p, cs) for p in project.photos]
        xy = np.array([p[:2] for p in places if p])
        if len(xy):
            low, high = xy.min(0), xy.max(0)
            self.map.set_backdrop((*low, *high), satellite=True)
            self._kind = "Satellite Picture: Only a Rough Guide to Where the Ground Is"

    def _say(self) -> None:
        self.banner.setVisible(self.drawing)
        if not self.drawing:
            return
        words = ("Area outlined. Draw another, or go back." if self._count() > self._outlines else
                 "Click around the ground you want, then press Enter to close the outline.")
        self.banner_text.setText(f"<b>{words}</b>" + (f"<br>{self._kind}" if self._kind else ""))

    def _measure(self, on: bool) -> None:
        if on:
            for other in (self.color_button, self.edit_button, self.local_button):
                other.setChecked(False)
            if self.bounds_button.isChecked():
                self.bounds_button.setChecked(False)
                self._draw_bounds(False)
            self.measure.open()
            self.map.setFocus()
        else:
            self.measure.hide()
        self.map.set_measure(self.measure if on else None)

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
        path = layer_path(self.state.project.products, self.source.currentData())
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
        path = layer_path(self.state.project.products, self.source.currentData())
        self.map.placeholder = (f"No {self.source.currentText().lower()} yet. "
                                "Process the photos or open a GeoTIFF.")
        if self.source.currentData() == "dtm":
            self.map.placeholder = ("No ground model yet. Turn on Raster DTM under Additional "
                                    "Outputs and run Orthomosaic.")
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
        self.map.set_backdrop()
        self.map.set_raster(raster)
        self._kind = ""
        if raster is None and self.drawing and not self.state.rewriting:
            self._backdrop()
        self._say()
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
        self.measure_button.setEnabled(raster is not None)
        if raster is None:
            self.measure_button.setChecked(False)
        self.edit_button.setEnabled(
            imagery and self.source.currentData() == "orthomosaic"
            and self.state.project.results.model is not None)
        if self.dock is not None:
            self.dock.apply()

    def hideEvent(self, event):
        super().hideEvent(event)
        if not event.spontaneous():  # left the page, not just minimised
            self.stop_area()

    def showEvent(self, event):
        super().showEvent(event)
        if self.dock is not None:
            self.dock.apply()

    def _tone(self, rgba, extent):
        return tone.adjust(rgba, extent, self.color.adjustments, self._lighting)

    def _color_source(self):
        if self._lighting is None:
            return None, None
        return layer_path(self.state.project.products, self.source.currentData()), self._lighting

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
        if key == "dtm":  # an opened elevation file is taken as the surface model
            key = "dsm"
        setattr(self.state.project.products, key, path)
        self.source.setCurrentIndex(self.source.findData(key))
        self.state.touch(self.state.products_changed)
