"""Colour correction controls beside the orthomosaic."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel, QSlider,
                               QVBoxLayout, QWidget)

from photogrammetry.core import tone

from .state import AppState
from .widgets import OnOff, button, heading, muted
from .workers import run_task

TITLE = "Color Correction"
_HINTS = {"brightness": "Lighter or darker, keeping pure black and white",
          "contrast": "Difference between light and dark",
          "vibrancy": "Strengthens dull colors more than vivid ones",
          "saturation": "Strength of all colors",
          "hue": "Shifts every color around the color wheel",
          "warmth": "Right is warmer (more red), left is cooler (more blue)"}


class ColorPanel(QWidget):
    changed = Signal()

    def __init__(self, state: AppState, source):
        """source() gives the orthomosaic's path and its Lighting, or (None, None)."""
        super().__init__()
        self.state, self.source = state, source
        self._loading = False
        self.setFixedWidth(250)
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 0, 0, 0)
        column.addWidget(heading(TITLE), 0, Qt.AlignmentFlag.AlignHCenter)
        grid = QGridLayout()
        grid.setVerticalSpacing(2)
        self.sliders, self.values = {}, {}
        for row, name in enumerate(tone.SLIDERS):
            self._slider(grid, row, name, name.title(), _HINTS[name], -100)
        column.addLayout(grid)
        column.addSpacing(10)
        line = QHBoxLayout()
        label = QLabel("Even Out Lighting")
        self.even = OnOff()
        label.setToolTip("Gently lightens broad dark areas and darkens broad light ones")
        self.even.setToolTip(label.toolTip())
        self.even.toggled.connect(lambda _: self._edited())
        line.addWidget(label, 1)
        line.addWidget(self.even)
        column.addLayout(line)
        below = QGridLayout()
        self._slider(below, 0, "strength", "Strength",
                     "Higher evens more, but can hide real differences in the ground", 0)
        column.addLayout(below)
        column.addWidget(muted("The original file is not changed."))
        column.addStretch(1)
        column.addWidget(button("Reset", self.reset))
        self.save_button = button("Save Adjusted GeoTIFF…", self.save, primary=True)
        column.addWidget(self.save_button)
        state.project_replaced.connect(self.load)
        self.load()

    def _slider(self, grid, row, name, title, hint, low) -> None:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, 100)
        slider.setPageStep(10)
        label, value = QLabel(title), QLabel()
        value.setMinimumWidth(30)
        value.setAlignment(Qt.AlignmentFlag.AlignRight)
        for widget in (label, slider):
            widget.setToolTip(hint)
        grid.addWidget(label, 2 * row, 0)
        grid.addWidget(value, 2 * row, 1)
        grid.addWidget(slider, 2 * row + 1, 0, 1, 2)
        slider.valueChanged.connect(lambda _: self._edited())
        self.sliders[name], self.values[name] = slider, value

    @property
    def adjustments(self) -> tone.Adjustments:
        return tone.Adjustments(even=self.even.isChecked(),
                                **{n: s.value() for n, s in self.sliders.items()})

    def load(self) -> None:
        self._set(tone.Adjustments.of(self.state.project))

    def reset(self) -> None:
        self._set(tone.Adjustments())
        self._edited()

    def _set(self, a: tone.Adjustments) -> None:
        self._loading = True
        for name, slider in self.sliders.items():
            slider.setValue(getattr(a, name))
        self.even.setChecked(a.even)
        self._loading = False
        self._show()
        self.changed.emit()

    def _show(self) -> None:
        for name, slider in self.sliders.items():
            self.values[name].setText(str(slider.value()))
        self.sliders["strength"].setEnabled(self.even.isChecked())

    def _edited(self) -> None:
        if self._loading:
            return
        self._show()
        self.adjustments.store(self.state.project)
        self.state.set_modified()
        self.changed.emit()

    def save(self) -> None:
        path, lighting = self.source()
        if not path:
            self.state.message.emit("Make or open an orthomosaic first.")
            return
        suggested = Path(path).with_name(Path(path).stem + "_color.tif")
        target, _ = QFileDialog.getSaveFileName(self, "Save Adjusted GeoTIFF", str(suggested),
                                                "GeoTIFF (*.tif)")
        if not target:
            return
        settings = self.adjustments

        def work(progress):
            tone.export(path, target, settings, lighting, progress)
            return target

        if run_task(self, "Save Adjusted GeoTIFF", work, cancellable=True):
            self.state.message.emit(f"Saved {Path(target).name}")
