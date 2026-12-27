"""The settings on the Orthomosaic card: resolution, surface filters and extra outputs."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QVBoxLayout, QWidget)

from photogrammetry.core.options import SMOOTHING, OrthoOptions

from .dense_options import LABEL_WIDTH, segment_line
from .state import AppState
from .widgets import ChipRow, muted, rule

RESOLUTIONS = ((1, "1"), (2, "2"), (3, "3"), (5, "5"), (0, "Custom"))
ON_OFF = ((False, "Off"), (True, "On"))
HELP = {
    "resolution": "The orthomosaic's pixel size, in multiples of the ground sample distance."
                  "<br><b>1:</b> every detail the photos have. <b>Larger:</b> smaller files."
                  "<br><b>Custom:</b> your own pixel size.",
    "noise_filter": "Removes small spikes and pits from the surface the photos are draped on. "
                    "Needs a dense cloud.",
    "smoothing": "How much the draping surface is smoothed. Needs a dense cloud."
                 "<br><b>Sharp:</b> tighter roof edges. <b>Medium:</b> the standard."
                 "<br><b>Smooth:</b> calmer, softer edges. <b>Off:</b> raw.",
    "fill_hidden": "Ground beside buildings that no photo could see."
                   "<br><b>Filled:</b> takes the colour of the ground next to it. It isn't a "
                   "real picture of that spot.<br><b>Transparent:</b> left empty."
                   "<br>Both save the outlines in filled_ground.geojson.",
    "dtm": "A ground model with buildings, cars and trees taken off. It is approximate: check "
           "it before using it for design.",
}


class OrthoPanel(QWidget):
    def __init__(self, state: AppState, changed):
        super().__init__()
        self.state = state
        self.changed = changed
        self._rows: dict[str, tuple[ChipRow, list]] = {}
        self._boxes: dict[str, QCheckBox] = {}
        self._numbers: dict[str, tuple[QLineEdit, QLabel, QWidget]] = {}
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 8, 0, 4)
        column.setSpacing(8)

        column.addWidget(QLabel("<b>Resolution</b>"))
        segment_line(self, column, "resolution", "x GSD", RESOLUTIONS, HELP["resolution"])
        self._number(column, "custom", "Pixel Size")
        self.pixel = muted()
        column.addWidget(self.pixel)

        column.addWidget(rule())
        column.addWidget(QLabel("<b>DSM Filters</b>"))
        segment_line(self, column, "noise_filter", "Noise\nFiltering", ON_OFF, HELP["noise_filter"])
        segment_line(self, column, "smoothing", "Surface\nSmoothing", SMOOTHING, HELP["smoothing"])

        column.addWidget(rule())
        column.addWidget(QLabel("<b>Orthomosaic</b>"))
        segment_line(self, column, "fill_hidden", "Hidden\nGround",
                     ((True, "Filled"), (False, "Transparent")), HELP["fill_hidden"])
        self._box(column, "opaque", "Also a GeoTIFF without transparency")
        self._box(column, "tiles", "Google Maps tiles and KML")

        self.more = QPushButton(objectName="more")
        self.more.setCheckable(True)
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.toggled.connect(lambda _: self._enable())
        column.addWidget(self.more)
        self.extra = QWidget()
        inner = QVBoxLayout(self.extra)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(8)
        inner.addWidget(QLabel("<b>Grid DSM</b>"))
        self._checks(inner, (("grid_xyz", "XYZ"), ("grid_las", "LAS"), ("grid_laz", "LAZ")))
        self._number(inner, "grid_spacing", "Grid Spacing")
        inner.addWidget(rule())
        inner.addWidget(QLabel("<b>Raster DTM</b>"))
        self._box(inner, "dtm", "GeoTIFF", HELP["dtm"])
        segment_line(self, inner, "dtm_resolution", "x GSD",
                     ((1, "1"), (3, "3"), (5, "5"), (10, "10")), HELP["dtm"])
        inner.addWidget(rule())
        inner.addWidget(QLabel("<b>Contour Lines</b>"))
        inner.addWidget(muted("Drawn from the ground model, which is approximate."))
        self._checks(inner, (("contour_shp", "SHP"), ("contour_dxf", "DXF"),
                             ("contour_pdf", "PDF")))
        self._number(inner, "contour_base", "Base")
        self._number(inner, "contour_interval", "Interval")
        self._number(inner, "contour_resolution", "Resolution")
        self._number(inner, "contour_vertices", "Minimum\nVertices")
        column.addWidget(self.extra)
        self.load()

    def _box(self, column, name: str, text: str, tip: str = "") -> None:
        box = self._boxes[name] = QCheckBox(text)
        box.setToolTip(tip)
        box.clicked.connect(lambda on: self._set(name, bool(on)))
        column.addWidget(box)

    def _checks(self, column, items) -> None:
        line = QHBoxLayout()
        for name, text in items:
            self._box(line, name, text)
        line.addStretch(1)
        column.addLayout(line)

    def _number(self, column, name: str, label: str) -> None:
        holder = QWidget()
        grid = QGridLayout(holder)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        text = muted(label)
        text.setFixedWidth(LABEL_WIDTH)
        field = QLineEdit()
        field.editingFinished.connect(lambda: self._typed(name))
        unit = muted()
        unit.setFixedWidth(44)
        grid.addWidget(text, 0, 0)
        grid.addWidget(field, 0, 1)
        grid.addWidget(unit, 0, 2)
        self._numbers[name] = field, unit, holder
        column.addWidget(holder)

    def _typed(self, name: str) -> None:
        current = getattr(OrthoOptions.of(self.state.project), name)
        try:
            value = type(current)(float(self._numbers[name][0].text().replace(",", "")))
        except (ValueError, OverflowError):
            value = None
        # Only the contour base may be zero or below.
        if value is None or value != value or (name != "contour_base" and value <= 0):
            value = current
        self._numbers[name][0].setText(f"{value:g}")
        if value != current:
            self._set(name, value)

    def load(self) -> None:
        """Show the project's settings."""
        options = OrthoOptions.of(self.state.project)
        for name, (row, values) in self._rows.items():
            value = getattr(options, name)
            row.setCurrentIndex(values.index(value) if value in values else 0)
        for name, box in self._boxes.items():
            box.setChecked(getattr(options, name))
        for name, (field, unit, _) in self._numbers.items():
            field.setText(f"{getattr(options, name):g}")
            unit.setText("" if name == "contour_vertices" else self.state.project.crs.unit)
        self._enable()

    def _set(self, name: str, value) -> None:
        options = OrthoOptions.of(self.state.project)
        setattr(options, name, value)
        options.store(self.state.project)
        self._enable()
        self.state.set_modified()
        self.changed()

    def _enable(self) -> None:
        options = OrthoOptions.of(self.state.project)
        self._numbers["custom"][2].setVisible(options.resolution == 0)
        gsd = self.state.project.results.gsd
        self.pixel.setVisible(bool(gsd))
        if gsd:
            pixel = max(gsd * options.resolution if options.resolution else options.custom, gsd)
            self.pixel.setText(f"Pixel size about {pixel:.3f} {self.state.project.crs.unit}")
        open_ = self.more.isChecked()
        self.more.setText(("\u25be" if open_ else "\u25b8") + "  Additional Outputs")
        self.extra.setVisible(open_)
