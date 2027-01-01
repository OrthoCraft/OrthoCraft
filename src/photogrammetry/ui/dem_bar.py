"""Settings and the button that make the DTM from the ground class."""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QMessageBox, QWidget

from photogrammetry.core import dem

from .state import AppState
from .widgets import OnOff, button, muted
from .workers import run_task

DEFAULTS = {"cell": 10.0, "fill": True}


class DemBar(QWidget):
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        line = QHBoxLayout(self)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(QLabel("<b>DTM From Ground Class</b>"))
        line.addSpacing(12)
        line.addWidget(muted("Cell Size"))
        self.cell = QLineEdit()
        self.cell.setFixedWidth(64)
        self.cell.setToolTip("The size of one cell of the DTM, 1 cm or more.")
        line.addWidget(self.cell)
        line.addWidget(muted("cm"))
        line.addSpacing(12)
        label = muted("Fill Holes")
        line.addWidget(label)
        self.fill = OnOff()
        for widget in (label, self.fill):
            widget.setToolTip("On: carries the ground across where buildings, cars and trees "
                              "stood.\nOff: leaves those places empty.")
        line.addWidget(self.fill)
        line.addSpacing(12)
        self.make_button = button("Create DTM", self.make, primary=True)
        line.addWidget(self.make_button)
        line.addStretch(1)
        state.project_replaced.connect(self.load)
        self.load()

    def _saved(self) -> dict:
        return {**DEFAULTS, **self.state.project.settings.get("dem", {})}

    def load(self) -> None:
        saved = self._saved()
        self.cell.setText(f"{saved['cell']:g}")
        self.fill.setChecked(saved["fill"])

    def make(self) -> None:
        if self.state.processing:
            QMessageBox.information(self, "Create DTM", "Wait for processing to finish.")
            return
        try:
            cell = float(self.cell.text().replace(",", ""))
        except ValueError:
            cell = 0.0
        if not 1.0 <= cell <= 1000.0:
            QMessageBox.warning(self, "Create DTM", "Cell Size is from 1 to 1000 cm.")
            return
        fill = self.fill.isChecked()
        self.state.project.settings["dem"] = {"cell": cell, "fill": fill}
        self.state.release_files.emit()  # the old file can't be replaced while it is open
        failed = []

        def work(progress):
            try:
                return dem.make(self.state.project, cell, fill, progress)
            except (OSError, ValueError, RuntimeError, MemoryError) as exc:
                failed.append(str(exc) or "Not enough memory. Use a larger Cell Size.")

        path = run_task(self, "Creating the DTM", work, cancellable=True)
        if path:
            self.state.project.products.dem = str(path)
            self.state.message.emit(f"Created the DTM: {path.name}")
        self.state.touch(self.state.products_changed)  # shows it, or the one still there
        if failed:
            QMessageBox.warning(self, "Create DTM", failed[0])
