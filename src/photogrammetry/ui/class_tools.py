"""Contours and class editing in the 3D view: the two panels over the dense cloud."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QVBoxLayout, QWidget)

from photogrammetry.core import breaklines, classedit, classes, georef
from photogrammetry.pipeline import classify, outputs

from .camera_controls import screen_lines
from .widgets import button, rule
from .workers import run_task

MARGIN = 12
SET_TO = (("Ground", classes.GROUND), ("Unclassified", classes.UNCLASSIFIED),
          ("Low Veg", classes.LOW), ("High Veg", classes.HIGH),
          ("Building", classes.BUILDING), ("Noise", classes.NOISE))
MINOR, MAJOR = "#ffffff", "#ffd400"
PICKED = "#ff50c8"
SHOWN = 200_000  # most selected points highlighted
CLOSE = 10  # pixels: a click this near the first point closes the outline


def _row(*parts) -> QHBoxLayout:
    row = QHBoxLayout()
    for part in parts:
        if part is None:
            row.addStretch(1)
        else:
            row.addWidget(QLabel(part) if isinstance(part, str) else part)
    return row


class ClassTools(QObject):
    def __init__(self, view):
        super().__init__(view)
        self.view, self.state = view, view.state
        self.model = None  # the dense cloud the tools are on, when they are
        self.edits: classedit.Edits | None = None
        self.ground: classedit.Ground | None = None
        self.outline: list = []  # (x, y) on the view while drawing
        self.hover = None
        self.drawing = False
        self.picked = np.empty(0, np.int64)
        self.lines: list = []  # the contours shown
        self._line_actors: list = []
        self._picked_actor = None
        self._outline_actors: list = []
        self._add_contour_rows(view.cloud_panel)
        self._make_panel(view.plotter.interactor, view.cloud_panel)
        view.plotter.interactor.installEventFilter(self)  # asked before the camera controls

    # The panels ------------------------------------------------------------

    def _add_contour_rows(self, panel) -> None:
        self.contour_box = QWidget()
        box = QVBoxLayout(self.contour_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(6)
        box.addWidget(rule())
        switch = QWidget(objectName="segment")
        line = QHBoxLayout(switch)
        line.setContentsMargins(2, 2, 2, 2)
        line.setSpacing(1)
        pair = QButtonGroup(switch)
        self.off, self.on = panel._button("Off"), panel._button("On")
        for b in (self.off, self.on):
            b.setFixedWidth(34)
            pair.addButton(b)
            line.addWidget(b)
            b.clicked.connect(lambda _=False, b=b: self.set_contours(b is self.on))
        self.off.setChecked(True)
        box.addLayout(_row("<b>Contours</b>", None, switch))
        self.interval, self.every = QLineEdit(), QLineEdit("5")
        for field in (self.interval, self.every):
            field.setFixedWidth(52)
            field.setStyleSheet("padding: 2px 6px; font-size: 8.5pt;")
            field.editingFinished.connect(self.redraw_contours)
        self.unit = QLabel("ft")
        box.addLayout(_row("Interval", None, self.interval, self.unit))
        box.addLayout(_row("Major Every", None, self.every, "lines"))
        self.export_button = button("Export Contours…", self.export)
        self.export_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        box.addWidget(self.export_button)
        box.addWidget(rule())
        box.addWidget(QLabel("<b>Surface</b>"))
        self.spacing = QLineEdit()
        self.spacing.setFixedWidth(52)
        self.spacing.setStyleSheet("padding: 2px 6px; font-size: 8.5pt;")
        self.spacing.setToolTip("How far apart the surface's points are. A smaller spacing "
                                "keeps more\ndetail and makes a bigger file.")
        self.spacing_unit = QLabel("ft")
        box.addLayout(_row("Point Spacing", None, self.spacing, self.spacing_unit))
        self.surface_button = button("Export Surface…", self.export_surface)
        self.surface_button.setToolTip(
            "The ground as a TIN surface in a LandXML file, which Civil 3D imports as a\n"
            "surface. It carries straight across buildings, cars and clutter, and follows lines\n"
            "drawn on breakline layers.")
        self.surface_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        box.addWidget(self.surface_button)
        panel.layout().addWidget(self.contour_box)

    def _make_panel(self, parent, style_of) -> None:
        self.panel = QFrame(parent, objectName="cloudview")
        self.panel.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)  # shows over the viewer
        self.panel.setStyleSheet(style_of.styleSheet())
        self.panel.setCursor(Qt.CursorShape.ArrowCursor)
        self.panel.setFixedWidth(210)
        self.panel.installEventFilter(self)
        box = QVBoxLayout(self.panel)
        box.setContentsMargins(10, 8, 10, 10)
        box.setSpacing(6)
        box.addWidget(QLabel("<b>Edit Classes</b>"))
        self.classify_button = button("Classify Points", self.run_classify, primary=True)
        self.classify_button.setToolTip("Sorts the points into ground, vegetation, buildings "
                                        "and so on. Contours and editing need this.")
        box.addWidget(self.classify_button)
        self.editing = QWidget()
        inner = QVBoxLayout(self.editing)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(6)
        self.draw_button = button("Draw Selection", lambda: self.set_drawing(not self.drawing),
                                  primary=True)
        self.draw_button.setToolTip(
            "Click points round an area, then double-click, press Enter or click the first\n"
            "point. It takes every point inside it, at any depth, except classes turned off.\n"
            "Backspace removes a point, Esc cancels.")
        inner.addWidget(self.draw_button)
        self.count = QLabel()
        inner.addWidget(self.count)
        inner.addWidget(QLabel("<b>Set To</b>"))
        grid = QGridLayout()
        grid.setSpacing(4)
        inner.addLayout(grid)
        self.set_buttons = {}
        for i, (name, code) in enumerate(SET_TO):
            b = self.set_buttons[code] = style_of._button(name)
            b.setCheckable(False)
            b.clicked.connect(lambda _=False, c=code: self.set_class(c))
            grid.addWidget(b, i // 2, i % 2)
        inner.addWidget(rule())
        self.undo_button = button("Undo", lambda: self.step("undo"))
        self.redo_button = button("Redo", lambda: self.step("redo"))
        inner.addLayout(_row(self.undo_button, self.redo_button))
        box.addWidget(self.editing)
        for b in (self.classify_button, self.draw_button, self.undo_button, self.redo_button):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.panel.hide()

    def place(self) -> None:
        """The edit panel keeps to the top right corner."""
        self.panel.layout().activate()
        self.panel.resize(self.panel.width(), self.panel.sizeHint().height())
        self.panel.move(max(self.view.plotter.interactor.width() - self.panel.width() - MARGIN, 0),
                        MARGIN)

    # The cloud being worked on ----------------------------------------------

    def attach(self) -> None:
        """Called once the view has loaded something, or nothing."""
        model, view = self.view.model, self.view
        dense = self.state.project.products.dense
        usable = (model is not None and model.tiles is not None and model.order is not None
                  and view.source.currentData() == "dense" and bool(dense)
                  and Path(view._loaded) == Path(dense))
        self.model = model if usable else None
        self.ground, self.edits = None, None
        self.picked, self.outline, self.drawing = np.empty(0, np.int64), [], False
        self._line_actors, self._picked_actor, self._outline_actors = [], None, []
        self.lines = []
        ready = usable and model.cls is not None
        self.contour_box.setVisible(ready)
        self.panel.setVisible(usable)
        if not ready:
            self.off.setChecked(True)
        unit = self.state.project.crs.unit
        self.unit.setText("m" if unit == "m" else "ft")
        if not self.interval.text():
            self.interval.setText("0.25" if unit == "m" else "1.0")
        self.spacing_unit.setText(self.unit.text())
        if not self.spacing.text():
            self.spacing.setText("0.5" if unit == "m" else "2.0")
        if usable:
            self.classify_button.setVisible(not ready)
            self.editing.setVisible(ready)
            self._enable()
            self.place()
            self.panel.raise_()
        if view.cloud_panel.isVisible():
            view.cloud_panel.place()
        if ready and self.on.isChecked():
            self.redraw_contours()

    def run_classify(self) -> None:
        if self.model is None:
            return
        done = run_task(self.view, "Classify Points",
                        lambda progress: classify.run(self.state.project, progress),
                        cancellable=True)
        if done:
            self.view.reload()

    # Drawing the outline ------------------------------------------------------

    def set_drawing(self, on: bool) -> None:
        self.drawing, self.outline, self.hover = on and self.model is not None, [], None
        if self.drawing:
            self._pick(np.empty(0, np.int64))
            self.view.plotter.interactor.setFocus()
            self.state.message.emit("Click points round the area and double-click to close. "
                                    "Esc cancels.")
        self.draw_button.setText("Cancel Selection" if self.drawing else "Draw Selection")
        self._draw_outline()

    def eventFilter(self, obj, event):
        kind = event.type()
        if obj is self.panel:  # clicks on it must not reach the viewer underneath
            if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                        QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove,
                        QEvent.Type.Wheel):
                event.accept()
                return True
            return False
        if kind == QEvent.Type.Resize and self.panel.isVisible():
            self.place()
        if not self.drawing:
            return False
        if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            key = event.key()
            if key not in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter,
                           Qt.Key.Key_Backspace):
                return False
            event.accept()
            if kind == QEvent.Type.KeyPress:
                if key == Qt.Key.Key_Escape:
                    self.set_drawing(False)
                elif key == Qt.Key.Key_Backspace:
                    del self.outline[-1:]
                    self._draw_outline()
                else:
                    self.finish()
            return True
        if kind == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton:
                at = (event.position().x(), event.position().y())
                if len(self.outline) > 2 and self._apart(at, self.outline[0]) <= CLOSE:
                    self.finish()
                else:
                    self.outline.append(at)
                    self._draw_outline()
            return True
        if kind == QEvent.Type.MouseButtonDblClick:
            self.finish()
            return True
        if kind == QEvent.Type.MouseMove:
            self.hover = (event.position().x(), event.position().y())
            if self.outline:
                self._draw_outline()
            return True
        if kind == QEvent.Type.Wheel:  # the outline is on the screen: hold the view still
            return bool(self.outline)
        return kind == QEvent.Type.MouseButtonRelease

    @staticmethod
    def _apart(a, b) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _draw_outline(self) -> None:
        renderer, widget = self.view.plotter.renderer, self.view.plotter.interactor
        for actor in self._outline_actors:
            renderer.RemoveViewProp(actor)
        self._outline_actors = []
        points = self.outline + ([self.hover] if self.drawing and self.outline
                                 and self.hover else [])
        if self.drawing and len(points) > 1:
            ratio = widget.devicePixelRatioF()
            flipped = [(x * ratio, (widget.height() - y) * ratio) for x, y in points]
            cells = [[flipped[i], flipped[i + 1]] for i in range(len(flipped) - 1)]
            for color, width in (("#000000", 4), (PICKED, 2)):
                actor = screen_lines(cells, color, width * ratio)
                renderer.AddViewProp(actor)
                self._outline_actors.append(actor)
        self.view.plotter.render()

    def finish(self) -> None:
        outline = [p for i, p in enumerate(self.outline)
                   if not i or self._apart(p, self.outline[i - 1]) > 2]
        if len(outline) < 3:
            return
        self.set_drawing(False)
        self.select(outline)

    def matrix(self) -> np.ndarray:
        """Model coordinates to clip space, as the camera has it now."""
        renderer = self.view.plotter.renderer
        m = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1, 1)
        return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])

    def select(self, outline) -> None:
        """Take in the points inside an outline given in the view's own pixels."""
        widget, model = self.view.plotter.interactor, self.model
        xyz = np.asarray(model.data.points)
        matrix, size = self.matrix(), (widget.width(), widget.height())
        hidden = set(self.view.cloud_panel.hidden_classes)
        found = run_task(self.view, "Selecting points",
                         lambda progress: classedit.select(xyz, model.tiles, model.cls, matrix,
                                                           size, outline, hidden))
        self._pick(found if found is not None else np.empty(0, np.int64))

    def _pick(self, index: np.ndarray) -> None:
        self.picked = index
        top = self.view._top_layer()
        if self._picked_actor is not None:
            top.RemoveActor(self._picked_actor)
            self._picked_actor = None
        if len(index):
            some = index[:: max(1, len(index) // SHOWN)]
            cloud = pv.PolyData(np.asarray(self.model.data.points)[some])
            actor = pv.Actor(mapper=pv.DataSetMapper(cloud))
            actor.prop.color, actor.prop.lighting = PICKED, False
            actor.prop.point_size, actor.prop.opacity = 2, 0.6
            actor.SetPickable(False)
            top.AddActor(actor)
            self._picked_actor = actor
        self._enable()
        self.view.plotter.render()

    # Changing classes -----------------------------------------------------------

    def _enable(self) -> None:
        n = len(self.picked)
        self.count.setText(f"{n:,} points selected" if n else "Nothing selected")
        for b in self.set_buttons.values():
            b.setEnabled(bool(n))
        self.undo_button.setEnabled(bool(self.edits and self.edits.done))
        self.redo_button.setEnabled(bool(self.edits and self.edits.undone))

    def _editor(self) -> classedit.Edits:
        if self.edits is None:
            self.edits = getattr(self.model, "edits", None) or classedit.Edits(
                self.model, Path(self.state.project.products.dense))
            self.model.edits = self.edits  # undo outlasts leaving the page
        return self.edits

    def set_class(self, code: int) -> None:
        if self.model is None or not len(self.picked):
            return
        try:
            changed = self._editor().set(self.picked, code)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self.view, "Edit Classes", str(exc))
            return
        self._pick(np.empty(0, np.int64))
        self._apply(changed)

    def step(self, which: str) -> None:
        if self.model is None or self.edits is None:
            return
        changed = getattr(self.edits, which)()
        self._pick(np.empty(0, np.int64))
        if changed:
            self._apply(changed)

    def _apply(self, changed) -> None:
        index, before, after = changed
        if len(index):
            self.view.refresh_points(index)
            if self.ground is not None:
                self.ground.changed(index, before, after)
                if self.on.isChecked():
                    self.redraw_contours()
        self.state.message.emit(f"{len(index):,} points changed. Saved with the cloud.")
        self._enable()

    # Contours ----------------------------------------------------------------

    def set_contours(self, on: bool) -> None:
        (self.on if on else self.off).setChecked(True)
        self.redraw_contours()

    def _settings(self) -> tuple[float, int]:
        try:
            interval, every = float(self.interval.text()), int(self.every.text())
        except ValueError:
            raise ValueError("Interval and Major Every need numbers.") from None
        if not interval > 0 or every < 1:
            raise ValueError("Interval and Major Every must be more than zero.")
        return interval, every

    def _ground(self) -> classedit.Ground | None:
        model = self.model
        if self.ground is None:
            xyz, unit = np.asarray(model.data.points), self.state.project.crs.unit
            self.ground = run_task(self.view, "Finding the ground",
                                   lambda progress: classedit.Ground(xyz, model.cls, unit))
        return self.ground

    def make_contours(self) -> list:
        interval, _ = self._settings()
        ground = self._ground()
        return ground.contours(self.model.origin, interval) if ground is not None else []

    def redraw_contours(self) -> None:
        if self.model is None or self.model.cls is None:
            return
        top = self.view._top_layer()
        for actor in self._line_actors:
            top.RemoveActor(actor)
        self._line_actors, self.lines = [], []
        if self.on.isChecked():
            try:
                interval, every = self._settings()
                self.lines = self.make_contours()
            except ValueError as exc:
                self.off.setChecked(True)
                QMessageBox.warning(self.view, "Contours", str(exc))
                return
            lift = 0.1 / (1.0 if self.unit.text() == "m" else 0.3048)
            for major, color, width in ((False, MINOR, 1.2), (True, MAJOR, 2.6)):
                points, cells, n = [], [], 0
                for height, xy in self.lines:
                    if outputs._major(height, 0.0, interval, every) != major:
                        continue
                    at = np.column_stack([xy, np.full(len(xy), height + lift)])
                    points.append(at - self.model.origin)
                    cells.append(np.r_[len(xy), np.arange(n, n + len(xy))])
                    n += len(xy)
                if not points:
                    continue
                mesh = pv.PolyData(np.vstack(points).astype(np.float32), lines=np.hstack(cells))
                actor = pv.Actor(mapper=pv.DataSetMapper(mesh))
                actor.prop.color, actor.prop.lighting = color, False
                actor.prop.line_width = width
                actor.SetPickable(False)
                top.AddActor(actor)
                self._line_actors.append(actor)
        self.view.plotter.render()

    def export(self) -> None:
        if self.model is None:
            return
        name = f"{self.state.project.name} contours.dxf"
        start = str(Path(self.state.path).parent / name) if self.state.path else name
        path, chosen = QFileDialog.getSaveFileName(self.view, "Export Contours", start,
                                                   "DXF (*.dxf);;Shapefile (*.shp)")
        if path:
            self.export_to(path, "shp" if "shp" in chosen.lower() else "dxf")

    def export_to(self, path: str, kind: str = "dxf") -> Path | None:
        path = Path(path)
        if path.suffix.lower() not in (".dxf", ".shp"):
            path = path.with_name(f"{path.name}.{kind}")
        crs = self.state.project.crs
        try:
            interval, every = self._settings()
            lines = self.make_contours()
            if not lines:
                raise ValueError("There is no ground to draw contours from.")
            if path.suffix.lower() == ".shp":
                outputs.save_shp(path, lines, georef.wkt(crs))
            else:
                outputs.save_dxf(path, lines, 0.0, interval, crs.unit, every)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self.view, "Export Contours", str(exc))
            return None
        self.state.message.emit(f"Exported {len(lines):,} contour lines to {path.name}")
        return path

    # Surface -------------------------------------------------------------------

    def export_surface(self) -> None:
        if self.model is None:
            return
        name = f"{self.state.project.name} surface.xml"
        start = str(Path(self.state.path).parent / name) if self.state.path else name
        path, _ = QFileDialog.getSaveFileName(self.view, "Export Surface", start,
                                              "LandXML (*.xml)")
        if path:
            self.export_surface_to(path)

    def export_surface_to(self, path: str) -> Path | None:
        path = Path(path)
        if path.suffix.lower() != ".xml":
            path = path.with_name(f"{path.name}.xml")
        unit = self.state.project.crs.unit
        try:
            try:
                spacing = float(self.spacing.text())
            except ValueError:
                raise ValueError("Point Spacing needs a number.") from None
            if not spacing > 0:
                raise ValueError("Point Spacing must be more than zero.")
            ground, model = self._ground(), self.model
            if ground is None:
                return None

            lines, without = breaklines.lines_of(self.state.project)

            def work(progress):
                made = ground.surface(model.origin, spacing, lines)
                points, faces = made[:2]
                if len(faces):
                    outputs.save_landxml(path, points, faces, unit,
                                         f"{self.state.project.name} ground", lines)
                return len(points), len(faces), made[2] if len(made) > 2 else 0

            made = run_task(self.view, "Export Surface", work)
            if made is None:
                return None
            if not made[1]:
                raise ValueError("There is no ground to make a surface from.")
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self.view, "Export Surface", str(exc))
            return None
        told = f"Exported a surface of {made[0]:,} points to {path.name}"
        if lines:
            told += f", with {len(lines)} breakline{'s' if len(lines) > 1 else ''}"
        self.state.message.emit(told)
        notes = []
        if without:
            notes.append(f"{without} breakline{'s have' if without > 1 else ' has'} points with "
                         "no elevation, which were left out.")
        if made[2]:
            notes.append("Some breaklines cross each other. The surface may not follow them "
                         "where they do.")
        if notes:
            QMessageBox.information(self.view, "Export Surface", "\n\n".join(notes))
        return path
