"""Orthomosaic / surface model page."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMessageBox, QVBoxLayout, QWidget

from photogrammetry.core import crs as crs_mod
from photogrammetry.core.raster import Raster

from .map_view import MapView
from .state import AppState
from .widgets import Card, ChipRow, button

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
        box.addWidget(card)
        bar = QHBoxLayout()
        self.source = ChipRow(LAYERS)
        self.source.currentIndexChanged.connect(lambda _: self.reload())
        bar.addWidget(self.source)
        bar.addStretch(1)
        bar.addWidget(button("Open GeoTIFF…", self._open))
        fit = button("Fit", lambda: self.map.fit())
        bar.addWidget(fit)
        card.body.addLayout(bar)
        self.map = MapView(state)
        self.map.cursor_moved.connect(self.cursor_moved)
        card.body.addWidget(self.map, 1)
        state.project_replaced.connect(self.reload)
        state.products_changed.connect(self.reload)
        self.reload()

    def reload(self) -> None:
        path = getattr(self.state.project.products, self.source.currentData())
        self.map.placeholder = (f"No {self.source.currentText().lower()} yet. "
                                "Process the photos or open a GeoTIFF.")
        raster = None
        if path and Path(path).exists():
            try:
                raster = Raster(path)
            except (RuntimeError, ValueError) as exc:
                self.state.message.emit(str(exc))
        self.map.set_raster(raster)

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
