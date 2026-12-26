"""The settings on the Gaussian Splat card."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from photogrammetry.core.options import SPLAT_QUALITIES, SplatOptions

from .dense_options import segment_line
from .state import AppState

SCALES = ((0.5, "1/2"), (0.25, "1/4"), (0.125, "1/8"))
LIMITS = ((1_000_000, "1M"), (2_000_000, "2M"), (4_000_000, "4M"))
ON_OFF = ((True, "On"), (False, "Off"))
HELP = {
    "quality": "How long the splat trains.<br><b>Preview:</b> a quick look.<br><b>Standard:</b> "
               "good for most sites.<br><b>High:</b> sharpest, about twice the time of Standard.",
    "scale": "The photo size the splat learns from.<br><b>1/2:</b> most detail, most graphics "
             "memory.<br><b>1/4:</b> suits an 8 GB card.<br><b>1/8:</b> quickest.",
    "max_splats": "The most blobs the scene may use.<br><b>More:</b> finer detail, more graphics "
                  "memory and a larger file.",
    "mcmc": "<b>3DGS-MCMC.</b> Moves blobs to where they are needed and keeps their number at "
            "or under Maximum Splats.",
    "exposure": "Evens out brightness differences between photos, so they don't leave hazy "
                "patches.",
    "antialias": "<b>Mip-Splatting.</b> Less shimmer and fewer jagged edges when zoomed out.",
}


class SplatPanel(QWidget):
    def __init__(self, state: AppState, changed):
        super().__init__()
        self.state = state
        self.changed = changed
        self._rows: dict = {}
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 8, 0, 4)
        column.setSpacing(8)
        self._add(column, "quality", "Quality", tuple((k, t) for k, t, _ in SPLAT_QUALITIES))
        self._add(column, "scale", "Image Scale", SCALES)
        self.more = QPushButton(objectName="more")
        self.more.setCheckable(True)
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.toggled.connect(lambda _: self._enable())
        column.addWidget(self.more)
        self.extra = QWidget()
        inner = QVBoxLayout(self.extra)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(8)
        self._add(inner, "max_splats", "Maximum\nSplats", LIMITS)
        self._add(inner, "mcmc", "MCMC\nTraining", ON_OFF)
        self._add(inner, "exposure", "Exposure\nCompensation", ON_OFF)
        self._add(inner, "antialias", "Anti-aliasing", ON_OFF)
        column.addWidget(self.extra)
        self.load()

    def _add(self, column, name: str, label: str, items) -> None:
        segment_line(self, column, name, label, items, HELP[name])

    def load(self) -> None:
        """Show the project's settings."""
        options = SplatOptions.of(self.state.project)
        for name, (row, values) in self._rows.items():
            value = getattr(options, name)
            row.setCurrentIndex(values.index(value) if value in values else 0)
        self._enable()

    def _set(self, name: str, value) -> None:
        options = SplatOptions.of(self.state.project)
        setattr(options, name, value)
        options.store(self.state.project)
        self.state.set_modified()
        self.changed()

    def _enable(self) -> None:
        open_ = self.more.isChecked()
        self.more.setText(("\u25be" if open_ else "\u25b8") + "  Advanced Options")
        self.extra.setVisible(open_)
