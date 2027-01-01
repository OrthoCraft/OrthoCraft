"""Contours and class editing in the 3D view: the two panels over the dense cloud."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QVBoxLayout, QWidget)

from photogrammetry.core import breaklines, classedit, classes, contours, georef
from photogrammetry.pipeline import classify, outputs

from . import cloud_view
from .camera_controls import screen_lines
from .widgets import button, chip, heading, muted, rule
from .workers import run_task

MARGIN = 12
SET_TO = (("Ground", classes.GROUND), ("Unclassified", classes.UNCLASSIFIED),
          ("Low Veg", classes.LOW), ("High Veg", classes.HIGH),
          ("Building", classes.BUILDING), ("Noise", classes.NOISE))
MINOR, MAJOR = "#ffffff", "#ffd400"
PICKED = "#ff50c8"
LEFT_OUT = "#ff3b30"  # contour lines that exports skip
SHOWN = 200_000  # most selected points highlighted
CLOSE = 14  # pixels: this near the first corner, the next one snaps to it and closes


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
        self.corners: list = []  # of the outline being drawn, on the cloud, model coordinates
        self.hover = None
        self._seen = None  # the camera the outline was last drawn for
        self._looked = None  # which way it faced when the first corner went down
        view.plotter.renderer.AddObserver("StartEvent", lambda *_: self._follow())
        self.drawing = False
        self.picked = np.empty(0, np.int64)
        self.lines: list = []  # the contours made, shown when On
        self.out: set = set()  # numbers of the lines that exports skip
        self._made = ""  # contours.signature() of what they were made from
        self.chosen: set = set()  # contour lines selected
        self.areas: list = []  # interpolated across
        self.for_area = False  # the outline being drawn is one of them
        self._undo_out: list = []  # (left out before, where linework's undo stood)
        self._pressed = None
        self._band: tuple | None = None  # corners of a Shift+drag box
        self._band_actors: list = []
        self._line_actors: list = []
        self._picked_actor = None
        self._outline_actors: list = []
        self._add_contour_rows(view.cloud_panel)
        view.cloud_panel.reclassify_asked.connect(self.run_classify)
        self._make_panel(view.plotter.interactor, view.cloud_panel)
        view.plotter.interactor.installEventFilter(self)  # asked before the camera controls
        self.state.features_changed.connect(self._status)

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
            # as for a class: a click anywhere on the pair turns it the other way
            b.clicked.connect(lambda _=False: self.set_contours(not self._shown))
        self.off.setChecked(True)
        self._shown = False  # the clicked button is checked before the click is heard
        box.addLayout(_row(heading("Contours"), None, switch))
        self.create_button = button("Create Contours", self.create, primary=True)
        self.create_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.create_button.setToolTip(
            "Draws contours from the same surface Export Surface writes, at its Point Spacing,\n"
            "following lines on breakline layers. Nothing is redrawn until you press it again.")
        box.addWidget(self.create_button)
        self.status = muted()
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        self.interval, self.every = QLineEdit(), QLineEdit("5")
        for field in (self.interval, self.every):
            field.setFixedWidth(52)
            field.setStyleSheet("padding: 2px 6px; font-size: 8.5pt;")
        self.interval.editingFinished.connect(self._status)
        self.every.editingFinished.connect(self.redraw_contours)
        self.unit = QLabel("ft")
        box.addLayout(_row("Interval", None, self.interval, self.unit))
        box.addLayout(_row("Major Every", None, self.every, "lines"))
        choice = QWidget(objectName="segment")
        line = QHBoxLayout(choice)
        line.setContentsMargins(2, 2, 2, 2)
        line.setSpacing(1)
        group = QButtonGroup(choice)
        self.smoothing = {name: panel._button(name) for name in contours.SMOOTHING}
        for b in self.smoothing.values():
            group.addButton(b)
            line.addWidget(b)
            b.clicked.connect(lambda _=False: self._status())
        self.smoothing["Light"].setChecked(True)
        choice.setToolTip("Evens out jags in the lines. Light moves a line 0.2 ft at most,\n"
                          "Strong 1.5 ft. Press Update Contours to apply it. Export Surface\n"
                          "follows it too.")
        box.addWidget(QLabel("Smoothing"))
        box.addWidget(choice)
        self.area_button = button("Interpolate Area", self._draw_area)
        self.area_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.area_button.setToolTip(
            "Draw round an area as for Draw Selection. Its contours are redrawn from the\n"
            "ground around it, whatever is inside. Ctrl+Z takes the area back.")
        box.addWidget(self.area_button)
        self.all_button = button("Include All", self.include_all)
        self.all_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.all_button.setToolTip(
            "Click a contour to select it; Shift+click or Shift+drag a box for more.\n"
            "Delete leaves them out of exports (they turn red) and Ctrl+Z undoes it.\n"
            "Include All puts every line back.")
        box.addWidget(self.all_button)
        self.export_button = button("Export Contours…", self.export)
        self.export_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        box.addWidget(self.export_button)
        box.addWidget(rule())
        box.addWidget(heading("Surface"))
        self.spacing = QLineEdit()
        self.spacing.setFixedWidth(52)
        self.spacing.setStyleSheet("padding: 2px 6px; font-size: 8.5pt;")
        self.spacing.setToolTip("How far apart the surface's points are. A smaller spacing "
                                "keeps more\ndetail and makes a bigger file. Contours use it too.")
        self.spacing.editingFinished.connect(self._status)
        self.spacing_unit = QLabel("ft")
        box.addLayout(_row("Point Spacing", None, self.spacing, self.spacing_unit))
        self.surface_button = button("Export Surface…", self.export_surface)
        self.surface_button.setToolTip(
            "The ground as a TIN surface in a LandXML file, which Civil 3D imports as a\n"
            "surface. It carries straight across buildings, cars and clutter, and follows lines\n"
            "drawn on breakline layers. Unless Smoothing is Off, its contours at this Interval\n"
            "come out as smooth as the ones drawn here.")
        self.surface_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        box.addWidget(self.surface_button)
        panel.layout().addWidget(self.contour_box)

    def _make_panel(self, parent, style_of) -> None:
        self.panel = QFrame(parent, objectName="cloudview")
        self.panel.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)  # shows over the viewer
        self.panel.setStyleSheet(style_of.styleSheet())
        self.panel.setCursor(Qt.CursorShape.ArrowCursor)
        self.panel.setFixedWidth(cloud_view.WIDTH)
        self.panel.installEventFilter(self)
        box = QVBoxLayout(self.panel)
        box.setContentsMargins(12, 10, 12, 12)
        box.setSpacing(6)
        box.addWidget(heading("Edit Classes"), 0, Qt.AlignmentFlag.AlignHCenter)
        box.addWidget(rule())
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
            "Click corners round an area, then click the first one again (the ring), double-click\n"
            "or press Enter. It takes every point inside, at any depth, except classes turned\n"
            "off. Drag, scroll or middle-drag to move the view while drawing; after turning it,\n"
            "the area is taken as seen from above. Backspace removes a corner, Esc cancels.")
        inner.addWidget(self.draw_button)
        self.count = QLabel()
        inner.addWidget(self.count)
        inner.addWidget(heading("Set To"))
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
        box.addWidget(rule())
        self.cloud_button = button("Export Point Cloud…", self.export_cloud)
        self.cloud_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        box.addWidget(self.cloud_button)
        for b in (self.classify_button, self.draw_button, self.undo_button, self.redo_button):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.panel.hide()

    def place(self) -> None:
        """The edit panel keeps to the right of the View card, their lower edges level."""
        self.panel.layout().activate()
        self.panel.resize(self.panel.width(), self.panel.sizeHint().height())
        self.panel.move(MARGIN + cloud_view.WIDTH + 8,
                        max(self.view.plotter.interactor.height() - self.panel.height() - MARGIN, 0))
        cloud_view.round_off(self.panel)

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
        self._ground_mark = ""  # which points are ground, worked out when first asked
        self.picked, self.corners, self.drawing = np.empty(0, np.int64), [], False
        self._line_actors, self._picked_actor, self._outline_actors = [], None, []
        self.lines, self.out, self._made = [], set(), ""
        self.areas, self.for_area = [], False
        self.chosen, self._undo_out, self._band, self._band_actors = set(), [], None, []
        ready = usable and model.cls is not None
        self.contour_box.setVisible(ready)
        view.cloud_panel.reclassify.setVisible(ready)
        self.panel.setVisible(usable)
        if not ready:
            self.off.setChecked(True)
            self._shown = False
        unit = self.state.project.crs.unit
        self.unit.setText("m" if unit == "m" else "ft")
        if not self.interval.text():
            self.interval.setText("0.25" if unit == "m" else "1.0")
        self.spacing_unit.setText(self.unit.text())
        if not self.spacing.text():
            self.spacing.setText("0.3" if unit == "m" else "1.0")
        if usable:
            self.classify_button.setVisible(not ready)
            self.editing.setVisible(ready)
            self._enable()
            self.place()
            self.panel.raise_()
        if view.cloud_panel.isVisible():
            view.cloud_panel.place()
        if ready:
            try:
                if self._store().is_file():
                    self.lines, self.out, self._made = contours.load(self._store())
                    self.areas = contours.load_areas(self._store())
                    self._undo_out = self._area_undos()
                    self.set_contours(False)  # kept, but off until asked for
            except (OSError, ValueError, KeyError):
                pass  # unreadable: Create Contours makes them again
            self.redraw_contours()
            self._status()

    def run_classify(self) -> None:
        if self.model is None:
            return
        cloud = Path(self.state.project.products.dense)
        if classes.by_hand_mask(cloud, self.model.total_points).any() and QMessageBox.question(
                self.view, "Classify Points",
                "Classes you set by hand will be replaced. Classify all the points again?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        if self.edits is not None:
            self.edits.wait()  # its file is about to be written again
        done = run_task(self.view, "Classify Points",
                        lambda progress: classify.run(self.state.project, progress),
                        cancellable=True)
        if done:
            self.view.reload()

    # Drawing the outline ------------------------------------------------------

    def set_drawing(self, on: bool) -> None:
        self.drawing, self.corners, self.hover = on and self.model is not None, [], None
        self.for_area = False
        if self.drawing:
            self._pick(np.empty(0, np.int64))
            self.view.plotter.interactor.setFocus()
            self.state.message.emit("Click corners round the area, then the first one again "
                                    "to close. The view still moves. Esc cancels.")
        self.draw_button.setText("Cancel Selection" if self.drawing else "Draw Selection")
        self.area_button.setText("Interpolate Area")  # _draw_area renames it while in use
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
        if not self.drawing and self.model is not None and self._choose(event):
            return True
        if not self.drawing:
            return False
        if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            key = event.key()
            if event.matches(QKeySequence.StandardKey.Undo):
                key = Qt.Key.Key_Backspace  # takes back the last corner, not an earlier edit
            if key not in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter,
                           Qt.Key.Key_Backspace):
                return False
            event.accept()
            if kind == QEvent.Type.KeyPress:
                if key == Qt.Key.Key_Escape:
                    self.set_drawing(False)
                elif key == Qt.Key.Key_Backspace:
                    del self.corners[-1:]
                    self._draw_outline()
                else:
                    self.finish()
            return True
        # The camera gets everything else, so the view can be moved; plain clicks come
        # back through View3D._clicked as corners.
        if kind == QEvent.Type.MouseButtonDblClick:
            if event.button() == Qt.MouseButton.LeftButton:
                self.finish()
            return True
        if kind == QEvent.Type.MouseMove:
            self.hover = (event.position().x(), event.position().y())
            if self.corners:
                self._draw_outline()
        return False

    def add_corner(self, pos) -> None:
        """A click on the view while drawing: the next corner, or the first one again."""
        at = (pos.x(), pos.y())
        if self._snaps(at):
            self.finish()
            return
        # Exactly under the cursor; in a gap, level with the last corner.
        last = self.corners[-1][2] + self.model.origin[2] if self.corners else None
        found = self.view.place_at(pos, last)
        if found is None:
            self.state.message.emit("Nothing to click there.")
            return
        if not self.corners:
            self._looked = np.array(self.view.plotter.camera.direction)
        self.corners.append(np.asarray(found, float) - self.model.origin)
        self._draw_outline()

    def on_screen(self) -> list:
        """The corners as the view shows them now; those behind the eye left out."""
        if not self.corners:
            return []
        widget = self.view.plotter.interactor
        clip = np.column_stack([self.corners, np.ones(len(self.corners))]) @ self.matrix().T
        ahead = clip[:, 3] > 1e-9
        xy = clip[ahead, :2] / clip[ahead, 3:]
        return [((x + 1) / 2 * widget.width(), (1 - y) / 2 * widget.height()) for x, y in xy]

    def _snaps(self, at) -> bool:
        if len(self.corners) < 3:
            return False
        first = self.on_screen()[0]
        return float(np.hypot(at[0] - first[0], at[1] - first[1])) <= CLOSE

    def _follow(self) -> None:
        """Before each frame: keep the outline on the ground as the view moves."""
        if not self.drawing or not self.corners:
            return
        if self.matrix().tobytes() != self._seen:
            self._draw_outline(render=False)

    @staticmethod
    def _apart(a, b) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _draw_outline(self, render: bool = True) -> None:
        renderer, widget = self.view.plotter.renderer, self.view.plotter.interactor
        for actor in self._outline_actors:
            renderer.RemoveViewProp(actor)
        self._outline_actors = []
        self._seen = self.matrix().tobytes() if self.corners else None
        points = self.on_screen()
        if self.drawing and points:
            ratio = widget.devicePixelRatioF()
            closing = self.hover is not None and self._snaps(self.hover)
            if self.hover is not None:
                points = points + [points[0] if closing else self.hover]

            def flip(x, y):
                return x * ratio, (widget.height() - y) * ratio

            flipped = [flip(*p) for p in points]
            cells = [[flipped[i], flipped[i + 1]] for i in range(len(flipped) - 1)]
            # A ring on the first corner once three are down, larger when the cursor snaps.
            if len(self.corners) > 2:
                radius = (CLOSE if closing else 5) * ratio
                cx, cy = flipped[0]
                cells.append([(cx + radius * np.cos(a), cy + radius * np.sin(a))
                              for a in np.linspace(0, 2 * np.pi, 25)])
            if cells:
                for color, width in (("#000000", 5 if closing else 4),
                                     (PICKED, 3 if closing else 2)):
                    actor = screen_lines(cells, color, width * ratio)
                    renderer.AddViewProp(actor)
                    self._outline_actors.append(actor)
        if render:
            self.view.plotter.render()

    def finish(self) -> None:
        if len(self.corners) < 3:
            return
        matrix, size, outline = self._picture()
        apart = [p for i, p in enumerate(outline)
                 if not i or self._apart(p, outline[i - 1]) > 2]
        if len(apart) < 3:
            return
        area = self.for_area
        self.set_drawing(False)
        if area:
            self.interpolate(apart, matrix, size)
        else:
            self.select(apart, matrix, size)

    def _picture(self) -> tuple:
        """(matrix, size, outline) to pick by: the view as it is, or, if it has been turned
        since the first corner, straight down on the outline."""
        widget = self.view.plotter.interactor
        now = np.array(self.view.plotter.camera.direction)
        points = self.on_screen()
        if float(now @ self._looked) > 0.999 and len(points) == len(self.corners):
            return self.matrix(), (widget.width(), widget.height()), points
        xy = np.array(self.corners)[:, :2]
        low, high = xy.min(axis=0), xy.max(axis=0)
        margin = (high - low).max() * 0.02 + 1e-3
        low, high = low - margin, high + margin
        span = high - low
        size = tuple(int(v) for v in np.maximum(np.rint(span / span.max() * 2048), 1))
        matrix = np.array([[2 / span[0], 0, 0, -2 * low[0] / span[0] - 1],
                           [0, 2 / span[1], 0, -2 * low[1] / span[1] - 1],
                           [0, 0, 0, 0], [0, 0, 0, 1.0]])
        unit = (xy - low) / span
        return matrix, size, [(x * size[0], (1 - y) * size[1]) for x, y in unit]

    # Areas the contours are interpolated across -----------------------------

    def _draw_area(self) -> None:
        if self.drawing and self.for_area:
            self.set_drawing(False)
        else:
            self.set_drawing(True)
            self.for_area = self.drawing
            self.draw_button.setText("Draw Selection")  # the other button cancels this one
        self._status()

    def interpolate(self, outline, matrix=None, size=None) -> None:
        """Redraw the contours inside an outline on the view from the ground around it."""
        ground = self._ground()
        if ground is None:
            return
        widget = self.view.plotter.interactor
        if matrix is None:
            matrix, size = self.matrix(), (widget.width(), widget.height())
        cells = ground.cells_within(self.model.origin, matrix, size, outline)
        if not len(cells):
            self.state.message.emit("There is no ground in that area.")
            self._status()
            return
        self.areas.append(cells)
        if not self.create():
            self.areas.pop()
        self._status()

    def matrix(self) -> np.ndarray:
        """Model coordinates to clip space, as the camera has it now."""
        renderer = self.view.plotter.renderer
        m = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1, 1)
        return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])

    def select(self, outline, matrix=None, size=None) -> None:
        """Take in the points inside an outline given in the view's own pixels."""
        widget, model = self.view.plotter.interactor, self.model
        xyz = np.asarray(model.data.points)
        if matrix is None:
            matrix, size = self.matrix(), (widget.width(), widget.height())
        hidden = self.view.cloud_panel.hidden()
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
            self._ground_mark = ""
        self._status()
        self.state.message.emit(f"{len(index):,} points changed. Saved with the cloud.")
        self._enable()

    # Contours ----------------------------------------------------------------

    def set_contours(self, on: bool) -> None:
        (self.on if on else self.off).setChecked(True)
        self._shown = on
        if not on:
            self.chosen = set()
        self.redraw_contours()

    def _settings(self) -> tuple[float, int]:
        try:
            interval, every = float(self.interval.text()), int(self.every.text())
        except ValueError:
            raise ValueError("Interval and Major Every need numbers.") from None
        if not interval > 0 or every < 1:
            raise ValueError("Interval and Major Every must be more than zero.")
        return interval, every

    def _spacing(self) -> float:
        try:
            spacing = float(self.spacing.text())
        except ValueError:
            raise ValueError("Point Spacing needs a number.") from None
        if not spacing > 0:
            raise ValueError("Point Spacing must be more than zero.")
        return spacing

    def _smoothing(self) -> str:
        return next(name for name, b in self.smoothing.items() if b.isChecked())

    def _excluded(self) -> np.ndarray | None:
        """Where the points taken out of the ground by hand are."""
        model = self.model
        if model.order is None:
            return None
        auto = classes.automatic(Path(self.state.project.products.dense), model.total_points)
        if auto is None:
            return None
        gone = (auto[model.order] == classes.GROUND) & (model.cls != classes.GROUND)
        return np.asarray(model.data.points)[gone]

    def _ground(self) -> classedit.Ground | None:
        model = self.model
        if self.ground is None:
            xyz, unit = np.asarray(model.data.points), self.state.project.crs.unit
            self.ground = run_task(self.view, "Finding the ground",
                                   lambda progress: classedit.Ground(xyz, model.cls, unit))
        return self.ground

    def _store(self) -> Path:
        return Path(self.state.project.products.dense).with_name("contours.npz")

    def _signature(self) -> str:
        if not self._ground_mark:
            ground = np.packbits(self.model.cls == classes.GROUND)
            self._ground_mark = hashlib.sha1(ground.tobytes()).hexdigest()
        return contours.signature(Path(self.state.project.products.dense), self._settings()[0],
                                  self._spacing(), breaklines.lines_of(self.state.project)[0],
                                  self._smoothing(), self._ground_mark + "".join(
                                      f" {len(a)}@{a.mean(axis=0).round(1)}" for a in self.areas))

    def _status(self) -> None:
        """Say whether the lines still match, and enable what needs lines."""
        if self.model is None or self.model.cls is None:
            return
        for b in (self.all_button, self.export_button, self.area_button):
            b.setEnabled(bool(self.lines))
        self.area_button.setText("Cancel Area" if self.drawing and self.for_area
                                 else "Interpolate Area")
        if not self.lines:
            self.status.setText("None yet.")
            return
        try:
            old = self._signature() != self._made
        except (OSError, ValueError):
            old = True
        self.create_button.setText("Update Contours" if old else "Create Contours")
        said = f"{len(self.lines):,} lines"
        if self.areas:
            said += f", {len(self.areas)} area{'s' if len(self.areas) > 1 else ''} interpolated"
        if self.out:
            said += f", {len(self.out):,} left out"
        self.status.setText(said + (". Out of date: press Update Contours." if old else "."))

    def create(self) -> bool:
        if self.model is None or self.model.cls is None:
            return False
        try:
            interval, _ = self._settings()
            spacing, ground, origin = self._spacing(), self._ground(), self.model.origin
            if ground is None:
                return False
            runs, without = breaklines.lines_of(self.state.project)
            made, smoothing = self._signature(), self._smoothing()
            lines = run_task(self.view, "Create Contours",
                             lambda progress: ground.lines(origin, interval, spacing, runs,
                                                        smoothing=smoothing,
                                                        excluded=self._excluded(),
                                                        areas=self.areas))
            if lines is None:
                return False
            if not lines:
                raise ValueError("There is no ground to draw contours from.")
            near = 1.5 if self.state.project.crs.unit != "m" else 0.5  # smoothing moves lines
            self.out = contours.left_out_again(self.lines, self.out, lines, near)
            self.lines, self._made = lines, made
            self.chosen, self._undo_out = set(), self._area_undos()
            contours.save(self._store(), self.lines, self.out, self._made, self.areas)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self.view, "Contours", str(exc))
            return False
        self.set_contours(True)
        self._status()
        if without:
            self.state.message.emit(f"{without} breakline{'s have' if without > 1 else ' has'} "
                                    "points with no elevation, which were left out.")
        return True

    def _keep_out(self) -> None:
        try:
            contours.save(self._store(), self.lines, self.out, self._made, self.areas)
        except OSError as exc:
            QMessageBox.warning(self.view, "Contours", str(exc))
        self.redraw_contours()
        self._status()

    # Selecting lines: they never move, they are only left in or out of exports.

    def _choose(self, event) -> bool:
        """Watch the view's events for picking contours; True for those used up here."""
        kind = event.type()
        if kind not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress,
                        QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove,
                        QEvent.Type.MouseButtonRelease):
            return False  # others arrive while the window is being torn down
        if not (self.lines and self.on.isChecked()) or self.state.drawing:
            return False
        if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            undo = event.matches(QKeySequence.StandardKey.Undo) and self._can_undo()
            drop = event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.chosen
            clear = event.key() == Qt.Key.Key_Escape and self.chosen
            if not (undo or drop or clear):
                return False
            event.accept()
            if kind == QEvent.Type.KeyPress:
                if undo:
                    self.undo_left_out()
                elif drop:
                    self.leave_out()
                else:
                    self.choose(set())
            return True
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._pressed = (event.position().x(), event.position().y())
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.view.plotter.interactor.setFocus()
                self._band = (self._pressed, self._pressed)
                return True
        elif kind == QEvent.Type.MouseMove and self._band is not None:
            self._band = (self._band[0], (event.position().x(), event.position().y()))
            self._draw_band()
            return True
        elif (kind == QEvent.Type.MouseButtonRelease
              and event.button() == Qt.MouseButton.LeftButton and self._pressed is not None):
            at, start = (event.position().x(), event.position().y()), self._pressed
            boxed, self._band, self._pressed = self._band, None, None
            clicked = self._apart(at, start) <= 4
            if boxed is not None:
                self._draw_band()
                if clicked:
                    found = self.nearest(at)
                    self.choose(self.chosen ^ ({found} if found is not None else set()))
                else:
                    self.choose(self.chosen | self.inside(start, at))
                return True
            if clicked and event.modifiers() == Qt.KeyboardModifier.NoModifier:
                # A drawn line under the cursor wins; the camera still gets the event.
                taken = self.view._feature_at(event.position()) is not None
                found = None if taken else self.nearest(at)
                self.choose({found} if found is not None else set())
        return False

    def _draw_band(self) -> None:
        renderer, widget = self.view.plotter.renderer, self.view.plotter.interactor
        for actor in self._band_actors:
            renderer.RemoveViewProp(actor)
        self._band_actors = []
        if self._band is not None:
            ratio, high = widget.devicePixelRatioF(), widget.height()
            (x0, y0), (x1, y1) = self._band
            corners = [(x * ratio, (high - y) * ratio)
                       for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
            cells = [[corners[i], corners[i + 1]] for i in range(4)]
            for color, width in (("#000000", 4), (PICKED, 2)):
                actor = screen_lines(cells, color, width * ratio)
                renderer.AddViewProp(actor)
                self._band_actors.append(actor)
        self.view.plotter.render()

    def _screen(self, number: int) -> tuple[np.ndarray, np.ndarray]:
        """A line's vertices on the view, and which are in front of the camera."""
        widget = self.view.plotter.interactor
        size = np.array([widget.width(), widget.height()], float)
        height, xy = self.lines[number]
        p = np.column_stack([xy, np.full(len(xy), height)]) - self.model.origin
        clip = np.column_stack([p, np.ones(len(p))]) @ self.matrix().T
        ahead = clip[:, 3] > 1e-9
        screen = (clip[:, :2] / np.where(ahead, clip[:, 3], 1)[:, None] + 1) / 2 * size
        screen[:, 1] = size[1] - screen[:, 1]
        return screen, ahead

    def nearest(self, at, reach: float = 8.0) -> int | None:
        """The contour line nearest a place on the view."""
        best, found = reach, None
        for number in range(len(self.lines)):
            screen, ahead = self._screen(number)
            keep = ahead[:-1] & ahead[1:]
            if not keep.any():
                continue
            a, b = screen[:-1][keep], screen[1:][keep]
            along = b - a
            t = np.clip(((at - a) * along).sum(1) / np.maximum((along ** 2).sum(1), 1e-12), 0, 1)
            distance = float(np.hypot(*(a + along * t[:, None] - at).T).min())
            if distance < best:
                best, found = distance, number
        return found

    def inside(self, one, other) -> set:
        """The contour lines with any part in a box on the view."""
        low, high = np.minimum(one, other), np.maximum(one, other)
        found = set()
        for number in range(len(self.lines)):
            screen, ahead = self._screen(number)
            # Points along each piece too, so a long piece crossing a corner counts.
            steps = np.linspace(0, 1, 5)[:, None, None]
            along = (screen[:-1] + steps * (screen[1:] - screen[:-1]))[:, ahead[:-1] & ahead[1:]]
            if ((along >= low) & (along <= high)).all(axis=-1).any():
                found.add(number)
        return found

    def choose(self, numbers: set) -> None:
        if numbers == self.chosen:
            return
        self.chosen = set(numbers)
        if numbers:
            self.state.message.emit(f"{len(numbers):,} contour line{'s' if len(numbers) > 1 else ''}"
                                    " selected. Delete leaves them out of exports.")
        self.redraw_contours()

    def _area_undos(self) -> list:
        """An entry for each area, so Ctrl+Z takes them back even in a reopened project."""
        return [(None, self._stood()) for _ in self.areas]

    def _stood(self):
        return self.state._undo[-1] if self.state._undo else None

    def _can_undo(self) -> bool:
        """Whether the last change was to what is left out, not to the linework."""
        return bool(self._undo_out) and self._undo_out[-1][1] is self._stood()

    def leave_out(self) -> None:
        """Leave the selected lines out; if they all are already, put them back."""
        if not self.chosen:
            return
        self._undo_out.append((set(self.out), self._stood()))
        self.out = self.out - self.chosen if self.chosen <= self.out else self.out | self.chosen
        self.chosen = set()
        self._keep_out()

    def undo_left_out(self) -> None:
        if not self._undo_out:
            return
        before = self._undo_out.pop()[0]
        if before is not None:
            self.out = before
            self._keep_out()
        elif self.areas:
            last = self.areas.pop()
            if not self.create():
                self.areas.append(last)
            self._status()

    def _keep_out(self) -> None:
        try:
            contours.save(self._store(), self.lines, self.out, self._made, self.areas)
        except OSError as exc:
            QMessageBox.warning(self.view, "Contours", str(exc))
        self.redraw_contours()
        self._status()

    def include_all(self) -> None:
        self._undo_out.append((set(self.out), self._stood()))
        self.out, self.chosen = set(), set()
        self._keep_out()

    def redraw_contours(self) -> None:
        if self.model is None or self.model.cls is None:
            return
        top = self.view._top_layer()
        for actor in self._line_actors:
            top.RemoveActor(actor)
        self._line_actors = []
        if self.on.isChecked() and self.lines:
            try:
                interval, every = self._settings()
            except ValueError as exc:
                QMessageBox.warning(self.view, "Contours", str(exc))
                return
            kinds = [(MINOR, 1.2, []), (MAJOR, 2.6, []), (LEFT_OUT, 1.6, []), (PICKED, 4.0, [])]
            for number, (height, xy) in enumerate(self.lines):
                kind = (3 if number in self.chosen else 2 if number in self.out
                        else int(outputs._major(height, 0.0, interval, every)))
                kinds[kind][2].append((height, xy))
            for color, width, some in kinds:
                if not some:
                    continue
                points, cells, n = [], [], 0
                for height, xy in some:
                    at = np.column_stack([xy, np.full(len(xy), height)])
                    points.append(at - self.model.origin)
                    cells.append(np.r_[len(xy), np.arange(n, n + len(xy))])
                    n += len(xy)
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
                                                   "DXF (*.dxf);;Shapefile (*.shp);;PDF (*.pdf)")
        if path:
            kind = "shp" if "shp" in chosen.lower() else "pdf" if "pdf" in chosen.lower() else "dxf"
            self.export_to(path, kind)

    def export_to(self, path: str, kind: str = "dxf") -> Path | None:
        """The lines as shown: the ones made, less those left out."""
        path = Path(path)
        if path.suffix.lower() not in (".dxf", ".shp", ".pdf"):
            path = path.with_name(f"{path.name}.{kind}")
        crs = self.state.project.crs
        try:
            interval, every = self._settings()
            lines = [line for i, line in enumerate(self.lines) if i not in self.out]
            if not lines:
                raise ValueError("There are no contour lines to export. Press Create Contours.")
            if path.suffix.lower() == ".shp":
                outputs.save_shp(path, lines, georef.wkt(crs))
            elif path.suffix.lower() == ".pdf":
                outputs.save_pdf(path, lines, 0.0, interval, crs.unit)
            else:
                outputs.save_dxf(path, lines, 0.0, interval, crs.unit, every)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self.view, "Export Contours", str(exc))
            return None
        self.state.message.emit(f"Exported {len(lines):,} contour lines to {path.name}")
        return path

    # The cloud itself -----------------------------------------------------------

    def export_cloud(self) -> None:
        if self.model is None:
            return
        name = f"{self.state.project.name} dense cloud.las"
        start = str(Path(self.state.path).parent / name) if self.state.path else name
        path, chosen = QFileDialog.getSaveFileName(self.view, "Export Point Cloud", start,
                                                   "LAS (*.las);;Compressed LAZ (*.laz)")
        if path:
            self.export_cloud_to(path, "laz" if "laz" in chosen.lower() else "las")

    def export_cloud_to(self, path: str, kind: str = "las") -> Path | None:
        """A copy of the dense cloud with its classes."""
        path, source = Path(path), Path(self.state.project.products.dense)
        if path.suffix.lower() not in (".las", ".laz"):
            path = path.with_name(f"{path.name}.{kind}")

        def work(progress):
            if path.suffix.lower() == source.suffix.lower():
                shutil.copyfile(source, path)
                return True
            import laspy

            with laspy.open(source) as reader, \
                    laspy.open(path, mode="w", header=reader.header) as writer:
                done = 0
                for part in reader.chunk_iterator(2_000_000):
                    writer.write_points(part)
                    done += len(part)
                    progress(done / max(reader.header.point_count, 1), "Writing the point cloud")
            return True

        try:
            if path.resolve() == source.resolve():
                raise ValueError("That is the project's own cloud. Choose another name.")
            if not run_task(self.view, "Export Point Cloud", work):
                return None
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self.view, "Export Point Cloud", str(exc))
            return None
        self.state.message.emit(f"Exported the dense cloud to {path.name}")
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

            lines = ground.walls(model.origin, lines)

            interval, smoothing = self._settings()[0], self._smoothing()

            def work(progress):
                made = ground.calm_surface(model.origin, spacing, lines, self.areas, interval,
                                           smoothing)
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
