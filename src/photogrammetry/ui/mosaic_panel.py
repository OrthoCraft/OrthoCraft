"""Edit Mosaic: outline an area on the orthomosaic and redraw it from one photo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QMessageBox, QSpinBox,
                               QVBoxLayout)

from photogrammetry.core.raster import Raster
from photogrammetry.pipeline import mosaic_edit, splatfill
from photogrammetry.pipeline.align import work_folder

from .map_view import MapView
from .state import AppState
from .theme import settings
from .widgets import Card, ChipRow, button, heading, muted
from .workers import run_task

THUMB = 200  # pixels
SHOWN = 16  # photos offered
STYLES = (("Surface", "surface"), ("Flat", "flat"))


class SplatDialog(QDialog):
    """What to train a Splat Fill with. The last choice is offered again."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Splat Fill")
        form = QFormLayout(self)
        self.size_box = QComboBox()
        for name, scale in splatfill.SIZES:
            self.size_box.addItem(name, scale)
        kept = settings().value("splat/scale", splatfill.SCALE, float)
        self.size_box.setCurrentIndex(max(self.size_box.findData(kept), 0))
        self.size_box.setToolTip("The photo size the splat learns from. Larger is sharper and "
                                 "slower.")
        form.addRow("Photo size", self.size_box)
        self.steps_box = QSpinBox()
        self.steps_box.setRange(1000, 100_000)
        self.steps_box.setSingleStep(1000)
        self.steps_box.setValue(settings().value("splat/steps", splatfill.STEPS, int))
        self.steps_box.setToolTip("How long the splat trains. Type a number, or step it by 1000.")
        form.addRow("Training steps", self.steps_box)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Run")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def choice(self) -> tuple[float, int]:
        """(photo size, steps), which are remembered."""
        self.steps_box.interpretText()
        scale, steps = self.size_box.currentData(), self.steps_box.value()
        settings().setValue("splat/scale", scale)
        settings().setValue("splat/steps", steps)
        return scale, steps


class MosaicPanel(Card):
    edited = Signal()  # the orthomosaic file changed

    def __init__(self, state: AppState, view: MapView):
        super().__init__()
        self.state, self.view = state, view
        self.mosaic: mosaic_edit.Mosaic | None = None
        self.patch: mosaic_edit.Patch | None = None
        self.choices: list = []
        self.setFixedWidth(300)
        column = self.body
        column.addWidget(heading("Edit Mosaic"))
        column.addWidget(muted("Click around the area, then click the first corner again or "
                               "right-click to close it. Pick the photo that shows it best."))
        self.style_row = ChipRow(STYLES)
        self.style_row.setToolTip(
            "<b>Surface:</b> draws the photo on the surface model. For roofs, cars and ground."
            "<br><b>Flat:</b> draws it on a level plane, so tall thin things such as a tower "
            "keep their shape.")
        self.style_row.picked.connect(lambda _: self.outlined())
        column.addWidget(self.style_row)
        self.list = QListWidget()
        self.list.setIconSize(QSize(THUMB, THUMB * 2 // 3))
        self.list.setSpacing(4)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self._pick)
        column.addWidget(self.list, 1)
        self.splat_button = button("Splat Fill", self._splat)
        self.splat_button.setToolTip(
            "Redraws the area from a Gaussian splat trained on the photos of it, for torn or "
            "stepped roof edges and gutters.<br>Takes a few minutes.")
        column.addWidget(self.splat_button)
        self.fill_button = button("Generative Fill", self._fill)
        self.fill_button.setToolTip(
            "Paints over the area from what surrounds it, for ghosts and clutter no photo "
            "avoids.<br>Outline the whole object and its shadow. A thin rim outside the outline is "
            "repainted too.<br>The result is made up, so don't measure from it.")
        column.addWidget(self.fill_button)
        self.note = muted()
        column.addWidget(self.note)
        line = QHBoxLayout()
        self.apply_button = button("Apply", self._apply, primary=True)
        self.clear_button = button("Clear", self.view.clear_outline)
        line.addWidget(self.apply_button, 1)
        line.addWidget(self.clear_button)
        column.addLayout(line)
        self.undo_button = button("Undo Last Edit", self._undo)
        column.addWidget(self.undo_button)
        view.outline_changed.connect(self.outlined)
        self._enable()

    def event(self, event):
        # Esc and Ctrl+Z work the same with the focus on this card as on the map.
        if (event.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress)
                and self.view.outline_key(event)):
            return True
        return super().event(event)

    # Opening -------------------------------------------------------------

    def open(self) -> bool:
        try:
            self.mosaic = mosaic_edit.Mosaic(self.state.project)
        except (ValueError, RuntimeError, OSError) as exc:
            QMessageBox.warning(self, "Edit Mosaic", str(exc))
            return False
        self._reset()
        return True

    def close_mosaic(self) -> None:
        self.mosaic = None
        self._reset()

    def _reset(self) -> None:
        self.patch, self.choices = None, []
        self.list.blockSignals(True)
        self.list.clear()
        self.list.blockSignals(False)
        self.note.setText("")
        self.view.set_overlay(None)
        self._enable()

    def _enable(self) -> None:
        self.apply_button.setEnabled(self.patch is not None)
        self.fill_button.setEnabled(self.view.closed_outline() is not None)
        self.splat_button.setEnabled(self.view.closed_outline() is not None)
        self.view.set_filled(self.mosaic.filled() if self.mosaic else [])
        self.undo_button.setEnabled(bool(self.mosaic and self.mosaic.edits()))

    # Choosing ------------------------------------------------------------

    @property
    def flat(self) -> bool:
        return self.style_row.currentData() == "flat"

    def outlined(self) -> None:
        """The area changed: offer the photos that see it."""
        if self.mosaic is None:
            return
        outline = self.view.closed_outline()
        self._reset()
        if outline is None:
            return
        flat = self.flat
        try:
            window = self.mosaic.window(outline)
        except ValueError as exc:
            self.note.setText(str(exc))
            return

        def work(progress):
            choices = self.mosaic.choices(outline, flat)[:SHOWN]
            level = self.mosaic.level(outline) if flat else None
            step = max(max(window[2], window[3]) // THUMB, 1)
            thumbs = []
            for i, choice in enumerate(choices):
                progress(i / len(choices), f"Looking through photos: {i + 1} of {len(choices)}")
                rgb, _ = self.mosaic.draw(choice, window, step, level)
                thumbs.append(np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8)))
            return choices, thumbs

        found = run_task(self, "Edit Mosaic", work, cancellable=True)
        if found is None:
            return
        self.choices, thumbs = found
        if not self.choices:
            self.note.setText("No photo covers the whole area. Draw a smaller one.")
        self.list.blockSignals(True)
        for choice, pixels in zip(self.choices, thumbs):
            h, w = pixels.shape[:2]
            picture = QImage(pixels.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            item = QListWidgetItem(QIcon(QPixmap.fromImage(picture)),
                                   f"{Path(choice.name).stem[-4:]}\n{choice.tilt:.0f}\u00b0")
            item.setToolTip(f"{choice.name}\n{choice.tilt:.0f}\u00b0 from straight down")
            self.list.addItem(item)
        self.list.blockSignals(False)

    def _pick(self, row: int) -> None:
        outline = self.view.closed_outline()
        if self.mosaic is None or outline is None or not 0 <= row < len(self.choices):
            return
        choice, flat = self.choices[row], self.flat
        self.patch = None
        patch = run_task(self, "Edit Mosaic",
                         lambda progress: self._preview(progress, outline, choice, flat))
        if isinstance(patch, str):
            self.note.setText(patch)
            self.view.set_overlay(None)
        elif patch is not None:
            self.patch = patch
            self.note.setText("Preview. Apply keeps it.")
            self.view.set_overlay((patch.rgba, patch.extent))
        self._enable()

    def _preview(self, progress, outline, choice, flat):
        progress(0.3, "Matching colour and routing the seam")
        try:
            return self.mosaic.preview(outline, choice, flat)
        except ValueError as exc:
            return str(exc)

    def _splat(self) -> None:
        outline = self.view.closed_outline()
        if self.mosaic is None or outline is None:
            return
        cloud = self.state.project.products.dense
        if not cloud or not Path(cloud).exists():
            self.note.setText("Splat Fill needs the Dense Point Cloud. Run it first.")
            return
        if self.state.processing:
            QMessageBox.information(self, "Edit Mosaic", "Wait for processing to finish first.")
            return
        dialog = SplatDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        scale, steps = dialog.choice()
        self.list.blockSignals(True)
        self.list.setCurrentRow(-1)
        self.list.clearSelection()
        self.list.blockSignals(False)
        self.patch = None
        self.view.set_overlay(None)
        folder = work_folder(self.state.path)

        def work(progress):
            try:
                return self.mosaic.splat(outline, cloud, folder, progress, scale, steps)
            except ValueError as exc:
                return str(exc)

        patch = run_task(self, "Splat Fill", work, cancellable=True)
        if isinstance(patch, str):
            self.note.setText(patch)
        elif patch is not None:
            self.patch = patch
            self.note.setText("Splat preview, redrawn from the photos. Apply keeps it.")
            self.view.set_overlay((patch.rgba, patch.extent))
        self._enable()

    def _fill(self) -> None:
        outline = self.view.closed_outline()
        if self.mosaic is None or outline is None:
            return
        self.list.blockSignals(True)
        self.list.setCurrentRow(-1)
        self.list.clearSelection()
        self.list.blockSignals(False)
        self.patch = None

        def work(progress):
            progress(0.3, "Filling the area")
            try:
                return self.mosaic.fill(outline)
            except ValueError as exc:
                return str(exc)

        patch = run_task(self, "Generative Fill", work)
        if isinstance(patch, str):
            self.note.setText(patch)
            self.view.set_overlay(None)
        elif patch is not None:
            self.patch = patch
            self.note.setText("Generated preview, not from a photo. Apply keeps it and marks "
                              "the area.")
            self.view.set_overlay((patch.rgba, patch.extent))
        self._enable()

    # Changing the file ---------------------------------------------------

    def _change(self, action) -> bool:
        if self.state.processing:
            QMessageBox.information(self, "Edit Mosaic", "Wait for processing to finish first.")
            return False
        self.view.release_raster()
        try:
            action()
        except (ValueError, RuntimeError, OSError) as exc:
            QMessageBox.warning(self, "Edit Mosaic", str(exc))
            return False
        finally:
            self.view.swap_raster(Raster(self.mosaic.path))
            self.edited.emit()
        return True

    def _apply(self) -> None:
        patch = self.patch
        if patch is not None and self._change(lambda: self.mosaic.apply(patch)):
            self.view.clear_outline()

    def _undo(self) -> None:
        if self.mosaic is not None and self._change(self.mosaic.undo):
            self.view.clear_outline()
