"""The settings on the Orthomosaic card: resolution, surface filters and extra outputs."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QVBoxLayout, QWidget)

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
    "dsm_cell": "The size of one cell of the surface model (DSM), 1 cm or more. Needs a dense "
                "cloud.<br><b>Smaller:</b> sharper edges, bigger file, longer run.<br>Very large "
                "sites may get larger cells. The orthomosaic is not affected.",
    "fill_hidden": "Ground beside buildings that no photo could see."
                   "<br><b>Filled:</b> takes the colour of the ground next to it. It isn't a "
                   "real picture of that spot.<br><b>Transparent:</b> left empty."
                   "<br>Both save the outlines in filled_ground.geojson.",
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
        column.addWidget(QLabel("<b>DSM</b>"))
        self._number(column, "dsm_cell", "Cell Size")
        for widget in self._numbers["dsm_cell"][:2]:
            widget.setToolTip(HELP["dsm_cell"])
        segment_line(self, column, "noise_filter", "Noise\nFiltering", ON_OFF, HELP["noise_filter"])
        segment_line(self, column, "smoothing", "Surface\nSmoothing", SMOOTHING, HELP["smoothing"])

        column.addWidget(rule())
        column.addWidget(QLabel("<b>Orthomosaic</b>"))
        segment_line(self, column, "fill_hidden", "Hidden\nGround",
                     ((True, "Filled"), (False, "Transparent")), HELP["fill_hidden"])
        self._box(column, "opaque", "Also a GeoTIFF Without Transparency")
        self._box(column, "tiles", "Google Maps Tiles and KML")

        self.load()

    def _box(self, column, name: str, text: str, tip: str = "") -> None:
        box = self._boxes[name] = QCheckBox(text)
        box.setToolTip(tip)
        box.clicked.connect(lambda on: self._set(name, bool(on)))
        column.addWidget(box)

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
        if value is None or value != value or value <= 0:
            value = current
        if name == "dsm_cell":
            value = min(max(value, 1.0), 100.0)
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
            unit.setText("cm" if name == "dsm_cell" else self.state.project.crs.unit)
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
