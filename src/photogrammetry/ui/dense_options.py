"""The settings on the Dense Point Cloud card."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from photogrammetry.core import area, classes, denoise, edgeclean
from photogrammetry.core.denoise import raw_path
from photogrammetry.core.preview import ORTHO_STALE
from photogrammetry.core.options import DENSITIES, ENGINES, DenseOptions
from photogrammetry.core.project import UNITS, Layer
from photogrammetry.pipeline import dense
from photogrammetry.pipeline.align import work_folder

from .state import AppState
from .widgets import ChipRow, button, muted, rule
from .workers import run_task

LABEL_WIDTH = 86
SCALES = ((1.0, "1"), (0.5, "1/2"), (0.25, "1/4"), (0.125, "1/8"))
MATCHES = tuple((n, str(n)) for n in range(2, 7))
NOISE = (("off", "Off"), ("light", "Light"), ("medium", "Medium"), ("strong", "Strong"))
CLEANUP = (("off", "Off"), ("normal", "Normal"), ("strong", "Strong"))
WINDOWS = ((7, "7 \u00d7 7"), (9, "9 \u00d7 9"), (11, "11 \u00d7 11"))
HELP = {
    "engine": "The program that measures depth.<br><b>OpenMVS:</b> faster and less noisy. Large "
              "sites are processed in blocks.<br><b>COLMAP:</b> the backup.",
    "scale": "The photo size that depth is measured on.<br><b>1:</b> full size. Slowest, and needs "
             "the most graphics memory.<br><b>1/2:</b> best heights for surveying.<br>"
             "<b>1/4:</b> about three times quicker than 1/2, with about twice the height noise."
             "<br><b>1/8:</b> a quick look.",
    "density": "How many points are kept.<br><b>Low:</b> smallest file.<br><b>Optimal:</b> enough "
               "for most drafting.<br><b>High:</b> every pixel of the scaled photo. Largest file.",
    "min_matches": "How many photos must agree on a point before it is kept.<br><b>Higher:</b> "
                   "less noise, but more gaps.<br><b>Lower:</b> fills more, with more noise.",
    "cross_check": "Checks each photo's depths against its neighbours' before joining them."
                   "<br><b>On:</b> less noise on roofs and flat ground, about twice the run "
                   "time, and fewer points on walls.<br><b>Off:</b> quicker.",
    "noise": "Removes loose points and small clusters floating above or below surfaces."
             "<br><b>Medium:</b> roofs and most sites.<br><b>Strong:</b> also drops small "
             "separate things, such as wires and thin branches.<br><b>Off:</b> every point.",
    "edge_cleanup": "Marks stray points near edges and surfaces as noise (class 7), so they "
                    "stay out of the surface model, orthomosaic and linework heights. No point is "
                    "moved or deleted.<br><b>Normal:</b> clear strays.<br><b>Strong:</b> more, "
                    "and may take thin things such as wires.<br><b>Off:</b> unmarks them all.",
    "thin": "<b>On:</b> fewer points on flat roads, slabs and roofs, and a moderate cut in "
            "vegetation. Every point stays at kerbs, eaves and corners. Much smaller files."
            "<br><b>Off:</b> evenly spaced points everywhere.",
    "fine_points": "How many points to keep inside a fine outline. Counts are from a curb "
                   "test, per square metre.<br><b>Fewer:</b> spaced and thinned like the rest, "
                   "about 8,000.<br><b>More:</b> twice as close, flat ground thinned, about "
                   "23,000.<br><b>All:</b> everything measured, about 38,000.",
    "blend": "How far outside a fine outline its points mix into the rest. Inside the outline "
             "is all fine detail either way.<br><b>0.5 ft:</b> narrow (0.15 m).<br><b>1 ft:</b> "
             "the usual (0.30 m).<br><b>1.5 ft:</b> widest (0.46 m), for surfaces that differ "
             "more.",
    "fine": "Outline curbs or building edges to measure them on the full size photos, for about "
            "four times as many points there. Draw a closed polygon on the Orthomosaic page; it "
            "goes on the <b>FINE</b> layer. Takes effect the next time the dense cloud runs, "
            "with OpenMVS.",
    "area": "Outline your site to process only that ground, which is quicker and smaller. "
            "Draw a closed polygon on the Orthomosaic page; it goes on the <b>AREA</b> layer. "
            "Delete the polygon to process the whole site again.",
    "window": "The patch of pixels compared between photos.<br><b>7 \u00d7 7:</b> finer detail, more "
              "noise.<br><b>9 \u00d7 9:</b> steadier, best for oblique "
              "photos.<br><b>11 \u00d7 11:</b> smoothest, softer edges."}


def segment_line(panel, column, name: str, label: str, items, tip: str = "") -> None:
    """A labelled row of choices; panel._set(name, value) is called on a pick."""
    row = ChipRow(tuple((title, str(value)) for value, title in items))
    row.setObjectName("segment")
    row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    row.layout().setContentsMargins(3, 3, 3, 3)
    row.layout().setSpacing(2)
    values = [value for value, _ in items]
    row.picked.connect(lambda i: panel._set(name, values[i]))
    panel._rows[name] = row, values
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    text = muted(label)
    text.setFixedWidth(LABEL_WIDTH)
    text.setToolTip(tip or HELP[name])
    row.setToolTip(tip or HELP[name])
    grid.addWidget(text, 0, 0, Qt.AlignmentFlag.AlignVCenter)
    grid.addWidget(row, 0, 1, Qt.AlignmentFlag.AlignVCenter)
    column.addLayout(grid)


class DensePanel(QWidget):
    report = Signal()  # open the Dense Cloud part of the quality report
    draw_area = Signal()  # go and draw the processing area

    def __init__(self, state: AppState, changed):
        super().__init__()
        self.state = state
        self.changed = changed
        self._rows: dict[str, tuple[ChipRow, list]] = {}
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 8, 0, 4)
        column.setSpacing(8)
        segment_line(self, column, "engine", "Engine", ENGINES)
        segment_line(self, column, "scale", "Image Scale", SCALES)
        segment_line(self, column, "density", "Point Density", tuple((k, t) for k, t, _ in DENSITIES))
        segment_line(self, column, "min_matches", "Minimum\nMatches", MATCHES)
        segment_line(self, column, "cross_check", "Cross-Check", ((False, "Off"), (True, "On")))
        segment_line(self, column, "noise", "Noise\nFiltering", NOISE)
        segment_line(self, column, "edge_cleanup", "Edge\nCleanup", CLEANUP)
        segment_line(self, column, "thin", "Thin Flat\nAreas", ((False, "Off"), (True, "On")))
        line = QHBoxLayout()
        label = muted("Area")
        label.setFixedWidth(LABEL_WIDTH)
        label.setToolTip(HELP["area"])
        self.area = QLabel()
        self.area.setToolTip(HELP["area"])
        draw = button("Draw Area\u2026", lambda: self._draw_area(area.LAYER, "#ffffff"))
        draw.setToolTip(HELP["area"])
        line.addWidget(label)
        line.addWidget(self.area, 1)
        line.addWidget(draw)
        column.addLayout(line)
        line = QHBoxLayout()
        label = muted("Fine Detail")
        label.setFixedWidth(LABEL_WIDTH)
        label.setToolTip(HELP["fine"])
        self.fine = QLabel()
        self.fine.setToolTip(HELP["fine"])
        draw = button("Draw Area\u2026", lambda: self._draw_area(area.FINE, "#00e5ff"))
        draw.setToolTip(HELP["fine"])
        line.addWidget(label)
        line.addWidget(self.fine, 1)
        line.addWidget(draw)
        column.addLayout(line)
        segment_line(self, column, "fine_points", "Fine Points",
                     (("fewer", "Fewer"), ("more", "More"), ("all", "All")))
        segment_line(self, column, "blend", "Edge Blend",
                     ((0.1524, "0.5 ft"), (0.3048, "1 ft"), (0.4572, "1.5 ft")))
        self.patch = button("Add Fine Detail to Current Cloud", self._add_patch)
        self.patch.setToolTip("Measures just the fine outlines on the full size photos and swaps "
                              "those points into the cloud you have.")
        column.addWidget(self.patch)
        self.apply = button("Apply to Current Cloud", self._apply)
        self.apply.setToolTip("Applies Noise Filtering and Edge Cleanup to the cloud you have, "
                              "without running it again. You can change them back.")
        column.addWidget(self.apply)
        self.note = muted()
        column.addWidget(self.note)
        self.more = QPushButton(objectName="more")
        self.more.setCheckable(True)
        self.more.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more.toggled.connect(lambda _: self._enable())
        column.addWidget(self.more)
        self.extra = QWidget()
        inner = QVBoxLayout(self.extra)
        inner.setContentsMargins(0, 0, 0, 0)
        segment_line(self, inner, "window", "Matching\nWindow Size", WINDOWS)
        column.addWidget(self.extra)

        self.result = QWidget()
        box = QVBoxLayout(self.result)
        box.setContentsMargins(0, 8, 0, 0)
        box.addWidget(rule())
        box.addWidget(QLabel("<b>With These Settings</b>"))
        line = QHBoxLayout()
        line.addWidget(muted("Point Spacing"), 1)
        self.spacing = QLabel()
        self.spacing.setStyleSheet("font-weight: 600;")
        line.addWidget(self.spacing)
        box.addLayout(line)
        column.addWidget(self.result)
        self.view_report = button("View Quality Report", self.report.emit)
        column.addWidget(self.view_report)
        self.load()

    def _cloud(self) -> Path | None:
        path = self.state.project.products.dense
        return Path(path) if path and Path(path).exists() else None

    def _wanted(self, cloud: Path) -> tuple[bool, bool]:
        """(noise filtering differs from the cloud's, edge cleanup differs)."""
        project = self.state.project
        options = DenseOptions.of(project)
        used = project.settings.get("dense_used", {}).get("noise", "off")
        # Only clouds that still have their unfiltered copy can be filtered again.
        return (raw_path(cloud).exists() and options.noise != used,
                options.edge_cleanup != classes.noise_level(cloud)[0])

    def _apply(self) -> None:
        cloud, project = self._cloud(), self.state.project
        if cloud is None or self.state.processing:
            return
        options = DenseOptions.of(project)
        unit = UNITS[project.crs.unit]
        spacing = options.spacing(project.results.gsd) * unit if project.results.gsd else 0.0
        refilter, clean = self._wanted(cloud)
        said = []
        if refilter:
            counts = run_task(self, "Filtering the dense cloud",
                              lambda p: denoise.refilter(cloud, options.noise, unit, spacing, p))
            if counts is None:
                return
            project.settings.setdefault("dense_used", {})["noise"] = options.noise
            said.append(f"{counts[1]:,} noise points removed, {counts[0]:,} kept.")
            clean = options.edge_cleanup != "off"  # the cloud was written again
        if clean:
            found = run_task(self, "Edge Cleanup", lambda p: edgeclean.run(
                cloud, project.crs.unit, options.edge_cleanup, p))
            if found is not None:
                said.append("Edge Cleanup marks removed." if found["level"] == "off" else
                            f"{found['marked']:,} points marked as noise "
                            f"({found['marked'] / max(found['total'], 1):.1%}).")
        if not said:
            return
        if project.products.orthomosaic:  # its surface came from the points as they were
            project.settings[ORTHO_STALE] = True
        self.state.touch(self.state.products_changed)
        self.changed()  # reloads this card, so the note goes on afterwards
        self.note.setText(" ".join(said) + " Run Orthomosaic again to update its surface model.")
        self.note.setVisible(True)

    def _add_patch(self) -> None:
        project = self.state.project
        if self._cloud() is None or self.state.processing:
            return
        snapshot = copy.deepcopy(project)
        folder = work_folder(self.state.path)
        done = run_task(self, "Adding fine detail",
                        lambda p: dense.run(snapshot, folder, p, patch_only=True), cancellable=True)
        if done is None or self.state.project is not project:
            return
        if self.state.project.products.orthomosaic:  # it can use the new surface
            project.settings[ORTHO_STALE] = True
        self.state.touch(self.state.products_changed)
        self.changed()
        self.note.setText("Fine detail added. Run Orthomosaic again to update its surface model.")
        self.note.setVisible(True)

    def _draw_area(self, layer: str, colour: str) -> None:
        project = self.state.project
        if project.layer(layer) is None:
            project.layers.append(Layer(layer, colour))
            self.state.set_modified()
        self.state.active_layer = layer
        self.draw_area.emit()

    def load(self) -> None:
        """Show the project's settings."""
        self.note.setText("")
        options = DenseOptions.of(self.state.project)
        for name, (row, values) in self._rows.items():
            value = getattr(options, name)
            row.setCurrentIndex(values.index(value) if value in values else 0)
        self._enable()

    def _set(self, name: str, value) -> None:
        options = DenseOptions.of(self.state.project)
        setattr(options, name, value)
        options.store(self.state.project)
        self._enable()
        self.state.set_modified()
        self.changed()

    def _enable(self) -> None:
        drawn = len(area.outlines(self.state.project))
        self.area.setText("Drawn outline" if drawn == 1 else f"{drawn} drawn outlines"
                          if drawn else "Whole site")
        fine = len(area.outlines(self.state.project, area.FINE))
        self.fine.setText("Drawn outline" if fine == 1 else f"{fine} drawn outlines"
                          if fine else "None")
        self.view_report.setVisible(self._cloud() is not None)
        self.patch.setVisible(self._cloud() is not None and fine > 0
                              and DenseOptions.of(self.state.project).engine == "openmvs")
        cloud = self._cloud()
        self.apply.setVisible(cloud is not None and any(self._wanted(cloud)))
        self.note.setVisible(bool(self.note.text()))
        # The one advanced setting, the window size, is COLMAP's.
        colmap = DenseOptions.of(self.state.project).engine == "colmap"
        self.more.setVisible(colmap)
        open_ = colmap and self.more.isChecked()
        self.more.setText(("\u25be" if open_ else "\u25b8") + "  Advanced Options")
        self.extra.setVisible(open_)
        results = self.state.project.results
        self.result.setVisible(bool(results.gsd))
        if results.gsd:
            spacing = DenseOptions.of(self.state.project).spacing(results.gsd)
            self.spacing.setText(f"about {spacing:.2f} {self.state.project.crs.unit}")
