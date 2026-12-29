"""GeoTIFF Export Options, laid out like Global Mapper's window of the same name."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QFileDialog, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QRadioButton, QStackedWidget, QVBoxLayout, QWidget)

from photogrammetry.core import linework, tiffexport as tx
from photogrammetry.core.project import KIND_POLYGON, UNITS

from .map_view import MapView
from .state import AppState
from .widgets import ChipRow, button, rule
from .workers import run_task

TABS = (("GeoTIFF Options", "options"), ("Tiling", "tiling"), ("Export Bounds", "bounds"))
UNIT_WORDS = {"m": "meters", "ft": "feet", "us-ft": "US feet"}
TYPES = (("8-bit Palette Image", tx.PALETTE), ("24-bit RGB (Full Color)", tx.RGB),
         ("Black and White (1 bit per pixel)", tx.MONO), ("Multi-Band", tx.MULTI),
         ("Elevation (16 bit integer)", tx.ELEV16), ("Elevation (32 bit integer)", tx.ELEV32),
         ("Elevation (32 bit floating point)", tx.FLOAT32))
VERTICAL = (("US Feet", "us-ft"), ("Feet", "ft"), ("Meters", "m"))
RESAMPLING = (("Default", "default"), ("Nearest", "near"), ("Bilinear", "bilinear"),
              ("Cubic", "cubic"))
COMPRESSION = (("LZW", "LZW"), ("Deflate (ZIP)", "DEFLATE"), ("JPEG", "JPEG"), ("None", "NONE"))
BOUNDS = (("All of It", "all"), ("What Is Visible on Screen", "screen"),
          ("Typed Coordinates", "typed"), ("Drawn Export Bounds", "box"),
          ("Crop to Selected Polygon", "polygon"))


def _title(text: str) -> QLabel:
    return QLabel(f"<b>{text}</b>")


def _field(text: str, width: int = 100) -> QLineEdit:
    e = QLineEdit(text)
    e.setFixedWidth(width)
    return e


def _line(*parts, indent: int = 0) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setContentsMargins(indent, 0, 0, 0)
    for part in parts:
        row.addWidget(QLabel(part) if isinstance(part, str) else part)
    row.addStretch(1)
    return row


def _check(text: str, on: bool, tip: str = "") -> QCheckBox:
    box = QCheckBox(text)
    box.setChecked(on)
    box.setToolTip(tip)
    return box


class ExportWindow(QDialog):
    def __init__(self, state: AppState, view: MapView, source: str, title: str, parent=None,
                 shift=None, save=None):
        """For a local copy give the shift, and save(options, area, polygon) to write it.
        Typed coordinates are then local ones."""
        super().__init__(parent, objectName="sheet")
        self.state, self.view, self.source, self.layer_title = state, view, source, title
        self.shift, self.save = shift, save
        self.boxed = None  # the last box drawn on the map
        self.full, self.dx, self.dy, self.heights = tx.size_of(source)
        if shift is not None:
            self.full = tx.local_bounds(source, shift)
            self.dx, self.dy = self.dx * shift.scale, self.dy * shift.scale
        self.unit = state.project.crs.unit
        self.setWindowTitle("GeoTIFF Export Options")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(QLabel("GeoTIFF Export Options", objectName="banner"))
        column = QVBoxLayout()
        column.setContentsMargins(18, 12, 18, 14)
        outer.addLayout(column, 1)
        self.tabs = ChipRow(TABS)
        column.addLayout(_line(self.tabs))
        self.pages = QStackedWidget()
        for page in (self._options_tab(), self._tiling_tab(), self._bounds_tab()):
            self.pages.addWidget(page)
        self.tabs.currentIndexChanged.connect(self.pages.setCurrentIndex)
        column.addWidget(self.pages, 1)
        foot = QHBoxLayout()
        column.addLayout(foot)
        foot.addStretch(1)
        self.export_button = button("Save as Local" if save else "Export…", self._export,
                                    primary=True)
        for b in (self.export_button, button("Cancel", self.reject)):
            b.setAutoDefault(False)  # Enter in a field mustn't press them
            foot.addWidget(b)
        view.cropped.connect(self._boxed)
        drawn = state.project.settings.get("export_bounds")
        if drawn:  # drawn on the map before the window was opened
            self._use_box(drawn)
        self.finished.connect(lambda _: self.view.set_cropping(False))
        self._enable()

    # The tabs ---------------------------------------------------------------

    def _options_tab(self) -> QWidget:
        page = QWidget()
        columns = QHBoxLayout(page)
        columns.setContentsMargins(0, 8, 0, 0)
        columns.setSpacing(24)
        a = QVBoxLayout()
        a.setSpacing(6)
        columns.addLayout(a, 1)
        a.addWidget(_title("File Type"))
        self.types = QButtonGroup(self)
        self.type_buttons = {}
        self.bits, self.bands = _field("8", 46), _field("4", 46)
        for text, key in TYPES:
            radio = self.type_buttons[key] = QRadioButton(text)
            self.types.addButton(radio)
            radio.setEnabled((key in tx.HEIGHT_TYPES) == self.heights)
            radio.toggled.connect(lambda _: self._enable())
            if key == tx.MULTI:
                a.addLayout(_line(radio, self.bits, "bits per band", self.bands, "bands"))
            else:
                a.addWidget(radio)
        a.addWidget(rule())
        a.addWidget(_title("Vertical Units"))
        self.vertical = ChipRow(VERTICAL)
        self.vertical.setCurrentIndex(self.vertical.findData(self.unit))
        self.vertical.setEnabled(self.heights)
        a.addLayout(_line(self.vertical))
        a.addWidget(_title("Resampling"))
        self.resampling = ChipRow(RESAMPLING)
        self.resampling.setToolTip("Only used when the pixel size changes.")
        a.addLayout(_line(self.resampling))
        a.addWidget(rule())
        a.addWidget(_title("Sample Spacing / Scale"))
        self.x, self.y = _field(f"{self.dx:.6g}"), _field(f"{self.dy:.6g}")
        words = UNIT_WORDS[self.unit]
        a.addLayout(_line("X-axis", self.x, words))
        a.addLayout(_line("Y-axis", self.y, words))
        self.square = _check("Always Generate Square Pixels", True)
        a.addWidget(self.square)
        self.fixed = _check("Export at the Fixed Scale 1:", False,
                            "Pixel size on the ground is the scale divided by the DPI, in inches.")
        self.scale = _field("240", 70)
        a.addLayout(_line(self.fixed, self.scale))
        a.addStretch(1)

        b = QVBoxLayout()
        b.setSpacing(6)
        columns.addLayout(b, 1)
        b.addWidget(_title("TIFF Format Options"))
        self.dpi = _field("0", 60)
        b.addLayout(_line("DPI Value to Save in Image (0 for None)", self.dpi))
        b.addWidget(_title("Compression"))
        self.compression = ChipRow(COMPRESSION)
        self.compression.setCurrentIndex(self.compression.findData("NONE"))
        b.addLayout(_line(self.compression))
        self.transparent = _check("Make Background (Void) Pixels Transparent", True)
        self.tiled = _check("Use Tile Rather than Strip Orientation", True)
        b.addWidget(self.transparent)
        b.addWidget(self.tiled)
        self.quality = _field("75", 60)
        b.addLayout(_line("JPEG-in-TIFF Quality", self.quality))
        self.nodata = _field("-32767", 80)
        b.addLayout(_line("Elevation No-Data Value", self.nodata))
        b.addWidget(rule())
        self.lines = _check("Save Linework on the Image", False,
                            "Draws the visible linework layers into the picture.")
        self.gaps = _check("Interpolate to Fill Small Gaps", False)
        self.tfw = _check("Generate TFW (World) File", True)
        self.prj = _check("Generate PRJ File", True)
        self.overviews = _check("Write GeoTIFF Overviews (Pyramid)", True)
        for box in (self.lines, self.gaps, self.tfw, self.prj, self.overviews):
            b.addWidget(box)
        b.addStretch(1)

        self.type_buttons[tx.FLOAT32 if self.heights else tx.RGB].setChecked(True)
        self.compression.picked.connect(lambda _: self._enable())
        for box in (self.square, self.fixed):
            box.toggled.connect(lambda _: self._enable())
        for field in (self.x, self.scale, self.dpi):
            field.textEdited.connect(lambda _: self._enable())
        return page

    def _tiling_tab(self) -> QWidget:
        page = QWidget()
        a = QVBoxLayout(page)
        a.setContentsMargins(0, 12, 0, 0)
        a.setSpacing(12)
        self.tiling = QButtonGroup(self)
        self.tile_buttons = {}
        for key, text in (("none", "No Tiling (One File)"), ("grid", "Split into Rows and Columns"),
                          ("pixels", "Tile Size in Pixels"), ("ground", "Tile Size on the Ground")):
            self.tile_buttons[key] = QRadioButton(text)
            self.tiling.addButton(self.tile_buttons[key])
        self.tile_fields = {"grid": (_field("2", 60), _field("2", 60)),
                            "pixels": (_field("10000", 80), _field("10000", 80)),
                            "ground": (_field("500", 80), _field("500", 80))}
        a.addWidget(self.tile_buttons["none"])
        for key, between, after in (("grid", "rows", "columns"), ("pixels", "x", "pixels"),
                                    ("ground", "x", UNIT_WORDS[self.unit])):
            first, second = self.tile_fields[key]
            a.addLayout(_line(self.tile_buttons[key], first, between, second, after))
        a.addWidget(rule())
        self.skip_empty = _check("Skip Empty Tiles", True)
        a.addWidget(self.skip_empty)
        a.addStretch(1)
        self.tile_buttons["none"].setChecked(True)
        for radio in self.tile_buttons.values():
            radio.toggled.connect(lambda _: self._enable())
        return page

    def _bounds_tab(self) -> QWidget:
        page = QWidget()
        page.setToolTip("Only limits this export. The AOI is not changed.")
        a = QVBoxLayout(page)
        a.setContentsMargins(0, 12, 0, 0)
        a.setSpacing(12)
        self.bounds = QButtonGroup(self)
        self.bound_buttons = {}
        for text, key in BOUNDS:
            radio = self.bound_buttons[key] = QRadioButton(
                f"All of the {self.layer_title}" if key == "all" else text)
            self.bounds.addButton(radio)
        west, south, east, north = self.full
        grid = QGridLayout()
        grid.setContentsMargins(26, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        self.typed = {}
        for i, (name, value) in enumerate((("North", north), ("South", south), ("East", east),
                                           ("West", west))):
            self.typed[name] = _field(f"{value:.2f}", 140)
            grid.addWidget(QLabel(name), i, 0)
            grid.addWidget(self.typed[name], i, 1)
        grid.setColumnStretch(2, 1)
        for key in ("all", "screen", "typed"):
            a.addWidget(self.bound_buttons[key])
        a.addLayout(grid)
        self.draw = button("Draw on Map…", self._draw)
        self.draw.setAutoDefault(False)
        a.addLayout(_line(self.bound_buttons["box"], self.draw))
        polygon = self.bound_buttons["polygon"]
        a.addWidget(polygon)
        polygon.setEnabled(self._polygon() is not None)
        polygon.setToolTip("Select a closed shape with the Linework panel first.")
        a.addStretch(1)
        self.bound_buttons["all"].setChecked(True)
        for radio in self.bound_buttons.values():
            radio.toggled.connect(lambda _: self._enable())
        return page

    # Choices ----------------------------------------------------------------

    @property
    def kind(self) -> str:
        return next(k for k, b in self.type_buttons.items() if b.isChecked())

    @property
    def bound(self) -> str:
        return next(k for k, b in self.bound_buttons.items() if b.isChecked())

    def _enable(self) -> None:
        if not hasattr(self, "bound_buttons"):
            return  # still being built
        kind, picture = self.kind, not self.heights
        color = kind == tx.RGB or kind == tx.MULTI
        self.bits.setEnabled(kind == tx.MULTI)
        self.bands.setEnabled(kind == tx.MULTI)
        jpeg = self.compression.findData("JPEG")
        self.compression._group.button(jpeg).setEnabled(color)
        if not color and self.compression.currentData() == "JPEG":
            self.compression.setCurrentIndex(self.compression.findData("DEFLATE"))
        self.quality.setEnabled(self.compression.currentData() == "JPEG")
        self.transparent.setEnabled(picture and kind != tx.MULTI)
        self.nodata.setEnabled(self.heights)
        self.prj.setEnabled(self.shift is None)  # a local copy has no coordinate system
        self.lines.setEnabled(picture and color and bool(self.state.project.features))
        self.gaps.setEnabled(self.heights or color)
        self.x.setEnabled(not self.fixed.isChecked())
        self.y.setEnabled(not self.fixed.isChecked() and not self.square.isChecked())
        self.scale.setEnabled(self.fixed.isChecked())
        if self.fixed.isChecked():
            try:
                spacing = float(self.scale.text()) / self._paper_dpi() * 0.0254 / UNITS[self.unit]
                self.x.setText(f"{spacing:.6g}")
                self.y.setText(f"{spacing:.6g}")
            except (ValueError, ZeroDivisionError):
                pass
        elif self.square.isChecked():
            self.y.setText(self.x.text())
        for key, fields in self.tile_fields.items():
            for field in fields:
                field.setEnabled(self.tile_buttons[key].isChecked())
        self.skip_empty.setEnabled(not self.tile_buttons["none"].isChecked())
        for field in self.typed.values():
            field.setEnabled(self.bound == "typed")
        self.draw.setEnabled(self.bound == "box")

    def _paper_dpi(self) -> int:
        try:
            dpi = int(self.dpi.text())
        except ValueError:
            dpi = 0
        return dpi if dpi > 0 else 300  # a scale needs a print resolution

    def _polygon(self):
        k = self.state.selected
        features = self.state.project.features
        if k is None or not 0 <= k < len(features) or features[k].kind != KIND_POLYGON:
            return None
        return features[k]

    def _draw(self) -> None:
        self.hide()
        self.view.set_cropping(True)
        self.view.window().activateWindow()
        self.view.setFocus()  # so Esc reaches the map
        self.state.message.emit("Click points and double-click to close, or drag a box. "
                                "Esc goes back.")

    def _boxed(self, box) -> None:
        self.view.set_cropping(False)
        if box is not None:
            self._use_box(box)
        self.show()

    def _use_box(self, box) -> None:
        self.boxed = tx.outline(box)
        if self.shift is None:  # for a local copy the typed fields are local coordinates
            es, ns = [p[0] for p in self.boxed], [p[1] for p in self.boxed]
            for name, value in zip(("West", "South", "East", "North"),
                                   (min(es), min(ns), max(es), max(ns))):
                self.typed[name].setText(f"{value:.2f}")
        self.bound_buttons["box"].setChecked(True)

    def area(self):
        """(west, south, east, north) to keep, or None for all."""
        if self.bound == "screen":
            return None if self.shift else tuple(self.view._visible_bounds())
        if self.bound == "box" and self.boxed is None:
            raise ValueError("Draw the export bounds on the map first.")
        if self.bound == "typed":
            west, south, east, north = (float(self.typed[n].text().replace(",", ""))
                                        for n in ("West", "South", "East", "North"))
            if east <= west or north <= south:
                raise ValueError("North must be above South, and East above West.")
            return west, south, east, north
        return None

    def _on_map(self):
        """Corners, in project coordinates, of what is on screen."""
        return tx.outline(tuple(self.view._visible_bounds()))

    def options(self) -> tx.Options:
        x = float(self.x.text())
        y = x if self.square.isChecked() else float(self.y.text())
        same = self.x.text() == f"{self.dx:.6g}" and (f"{y:.6g}" == f"{self.dy:.6g}")
        how = next(k for k, b in self.tile_buttons.items() if b.isChecked())
        sizes = () if how == "none" else tuple(float(f.text()) for f in self.tile_fields[how])
        bits, bands = int(self.bits.text()), int(self.bands.text())
        if self.kind == tx.MULTI and (bits not in (8, 16) or not 1 <= bands <= 4):
            raise ValueError("Multi-Band takes 8 or 16 bits and 1 to 4 bands.")
        dpi = self._paper_dpi() if self.fixed.isChecked() else int(self.dpi.text() or 0)
        return tx.Options(
            kind=self.kind, bits=bits, bands=bands,
            vertical=self.vertical.currentData() if self.heights else "",
            resampling=self.resampling.currentData(), spacing=None if same else (x, y), dpi=dpi,
            compression=self.compression.currentData(),
            quality=min(max(int(self.quality.text()), 1), 100),
            transparent=self.transparent.isChecked(), tiled=self.tiled.isChecked(),
            nodata=float(self.nodata.text()),
            linework=self.lines.isEnabled() and self.lines.isChecked(),
            fill_gaps=self.gaps.isEnabled() and self.gaps.isChecked(),
            tfw=self.tfw.isChecked(), prj=self.prj.isChecked(),
            overviews=self.overviews.isChecked(), tiling=(how, *sizes),
            skip_empty=self.skip_empty.isChecked())

    # Writing ----------------------------------------------------------------

    def _export(self) -> None:
        if self.save:
            self.export_to("")
            return
        start = f"{self.state.project.name} {self.layer_title.lower()}.tif"
        if self.state.path:
            start = str(Path(self.state.path).parent / start)
        path, _ = QFileDialog.getSaveFileName(self, "Export GeoTIFF", start, "GeoTIFF (*.tif)")
        if path:
            self.export_to(path)

    def export_to(self, path: str) -> list[Path] | None:
        try:
            options, area = self.options(), self.area()
        except ValueError as exc:
            text = str(exc)
            if text.startswith(("could not convert", "invalid literal")):
                text = "One of the number fields isn't a number."
            QMessageBox.warning(self, "Export GeoTIFF", text)
            return None
        polygon = None
        if self.bound == "polygon":
            feature = self._polygon()
            if feature is None:
                QMessageBox.warning(self, "Export GeoTIFF", "Select a closed shape first.")
                return None
            points, _ = linework.tessellate(feature, linework.TOLERANCE[self.unit])
            polygon = [(float(p[0]), float(p[1])) for p in points]
        if self.bound == "box":
            polygon = list(self.boxed)
        if self.shift is not None:
            if self.bound == "screen":
                polygon = self._on_map()
            if polygon is not None:
                polygon = [tuple(float(v) for v in self.shift.apply(e, n)) for e, n in polygon]
        if self.save:
            written = self.save(options, area, polygon)
            if written:
                self.accept()
            return written
        written = run_task(self, "Export GeoTIFF",
                           lambda progress: tx.export(self.state.project, self.source, path,
                                                      options, area, polygon, progress),
                           cancellable=True)
        if written:
            self.state.message.emit(f"Exported {written[0].name}" if len(written) == 1
                                    else f"Exported {len(written)} tiles to {written[0].parent}")
            self.accept()
        return written
