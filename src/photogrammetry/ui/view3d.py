"""Point cloud and mesh view with linework drawing on the surface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from osgeo import gdal
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QSlider,
                               QSpinBox, QSplitter, QVBoxLayout, QWidget)
from pyvistaqt import QtInteractor
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from photogrammetry.core.options import DenseOptions, OrthoOptions
from photogrammetry.core import breaklines, classes, dem, linework as geometry, model3d, pointlod
from photogrammetry.core.project import Feature, KIND_LINE, KIND_POINT, KIND_POLYGON, ROLE_OFF
from photogrammetry.pipeline import automark, outputs, photomatch

from .fine_panel import FinePanel
from . import cloud_view, theme
from .class_tools import ClassTools
from .camera_controls import Controls, screen_lines
from .measure_panel import MeasurePanel
from .point_card import PointCard
from .point_markers import PointMarkers
from .profile_view import Profile
from .snapping import line_snap
from .dem_bar import DemBar
from .state import TOOL_PAN, TOOL_SELECT, AppState
from .widgets import Card, ChipRow, button, chip, muted
from .workers import run_task

SOURCES = (("Dense Cloud", "dense"), ("Mesh", "mesh"), ("Sparse Cloud", "point_cloud"),
           ("Confidence", "confidence_cloud"), ("DSM", "dsm"), ("DTM", "dem"))
EXPORTED = {"dense": "Dense Cloud", "dsm": "DSM", "dem": "DTM"}  # what Export… saves
MARK = "#22e05a"
CARD_WIDTH = 420
MARKED_TABS = ("point_cloud", "dense")  # where control and check points are drawn


_loaded_model: list = [None, None]  # (path and time, Model): both 3D views use one copy


def _load(path: str, progress) -> model3d.Model:
    found = classes.file_of(Path(path))
    made = classes.version(path)
    if path.lower().endswith((".tif", ".tiff")):  # rewritten under the same name
        made += f"|{Path(path).stat().st_mtime_ns}"
    stamp = (path, made, found.exists() and found.stat().st_mtime)
    old, model = _loaded_model
    if old and old[:2] == stamp[:2] and getattr(model, "saved_mtime", None) == stamp[2]:
        _loaded_model[0] = stamp  # written from this very copy: nothing to read again
    if _loaded_model[0] != stamp:
        _loaded_model[:] = None, None  # let the old one go before reading the new
        _loaded_model[:] = stamp, model3d.load(path, progress)
    model = _loaded_model[1]
    if model.tiles is not None and model.widths is None:
        model.widths = pointlod.widths(np.asarray(model.data.points), model.tiles,
                                       lambda done: progress(done, "Sizing points"))
    return model


BACKGROUND = ("#171a1d", "#3d444c")  # bottom and top: soft and dark, so colours stand out


def _budget(detail: int, moving: bool) -> tuple[float, float]:
    """(most points to draw, most points per screen pixel) for a Level of Detail."""
    if detail >= 100 and not moving:
        return float("inf"), float("inf")
    budget, per_pixel = 1e6 * 100 ** (detail / 100), 0.25 * 40 ** (detail / 100)
    return (min(budget, 8e6), per_pixel / 2) if moving else (budget, per_pixel)


class View3D(QWidget):
    line_menu = Signal(str, int, object)  # as MapView's

    def __init__(self, state: AppState, source: str | None = None):
        super().__init__()
        self.state = state
        self.model: model3d.Model | None = None
        self._loaded = ""
        self._actors: list = []  # per tile, one actor for each level; or the mesh
        self._shown = None  # levels drawn of each tile
        self._framed = None  # the file the camera was last set up on
        self._spacing = None  # between each tile's points
        self._shaders: list = []  # one for each tile, holding its point width
        self._drawn = 0
        self._view_stamp = None
        self._sample = None
        self._filled = None  # levels of each tile holding points in the current colours
        self._version = 0  # of the model's classes, as drawn here
        self.tools_3d: ClassTools | None = None  # contours and class editing
        self._heights = None  # the ends of the height ramp
        self._overlays: list = []
        self._top = None  # renderer for linework, made when first needed
        self._depths: tuple = (None, None)  # (view, depth of the whole window) for hovering
        self._hover: QPointF | None = None
        self._snap: tuple | None = None
        self._snap_actors: list = []
        self._grab: dict | None = None  # the vertex being dragged
        self._info_at: np.ndarray | None = None  # the clicked point, in world coordinates
        self._info_actors: list = []
        self.card: PointCard | None = None  # made when a point is first clicked
        self.card_open = False
        self._fixed = source is not None
        self.dock = None
        self._picked_tab = False  # by the user, since the project opened

        box = QHBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        card = Card()
        box.addWidget(card)
        bar = QHBoxLayout()
        self.source = ChipRow(SOURCES)
        self.source.setCurrentIndex(self.source.findData(source or "point_cloud"))
        self.source.currentIndexChanged.connect(lambda _: self.reload())
        self.source.picked.connect(lambda _: setattr(self, "_picked_tab", True))
        bar.addWidget(self.source)
        self.profile = Profile(self) if source is None else None
        if self.profile:
            bar.addWidget(self.profile.button)
        bar.addStretch(1)
        self.info = muted()
        self.info.setWordWrap(False)
        bar.addWidget(self.info)
        # The controls drop to their own row when the window is too narrow for one.
        self.tools = QWidget()
        self.first_row, self.second_row = bar, QHBoxLayout()
        self.second_row.addStretch(1)
        bar = QHBoxLayout(self.tools)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(QLabel("Level of Detail"))
        self.detail = QSlider(Qt.Orientation.Horizontal)
        self.detail.setRange(0, 100)
        self.detail.setValue(state.detail)
        self.detail.setFixedWidth(130)
        self.detail.setToolTip("Left: fewer points, fastest. Far right: every point, all the "
                               "time.\nElevations for linework always use the whole dense cloud.")
        self.detail.valueChanged.connect(self._set_detail)
        bar.addWidget(self.detail)
        self.edl = chip("EDL")
        self.edl.setAutoExclusive(False)
        self.edl.setChecked(False)  # it rings every pinhole in black
        self.edl.setToolTip("Eye-Dome Lighting: shades edges and steps so shapes stand out.")
        self.edl.toggled.connect(lambda _: self._shade())
        self.smooth = chip("Smooth Color")
        self.smooth.setAutoExclusive(False)
        self.smooth.setChecked(False)
        self.smooth.setToolTip("Evens out speckle so manholes, valve boxes and paint stand out.\n"
                               "Off: each point's own colour.")
        self.smooth.toggled.connect(lambda _: self._recolor())
        bar.addWidget(self.smooth)
        bar.addWidget(QLabel("Point Size"))
        self.size = QSlider(Qt.Orientation.Horizontal)
        self.size.setRange(40, 250)
        self.size.setValue(self.size.minimum())
        self.size.setFixedWidth(90)
        self.size.setToolTip("Left: smaller, crisper points. Right: bigger, with fewer gaps.")
        self.size.valueChanged.connect(self._resize_points)
        bar.addWidget(self.size)
        self.exaggerate = chip("Errors \u00d750")
        self.exaggerate.setAutoExclusive(False)
        self.exaggerate.setToolTip("Exaggerate Errors: moves each green computed pin 50 times as "
                                   "far from its surveyed pin.")
        self.exaggerate.toggled.connect(lambda _: self._draw_points())
        if source is None:
            bar.addWidget(self.exaggerate)
        self.fine_button = chip("Fine Detail")
        self.fine_button.setAutoExclusive(False)
        self.fine_button.toggled.connect(self._show_fine)
        self.fine_panel: FinePanel | None = None
        if source is None:
            bar.addWidget(self.fine_button)
        self.measure_button = chip("Measure")
        self.measure_button.setAutoExclusive(False)
        self.measure_button.setToolTip("Area and volume inside an outline you draw.")
        self.measure_button.toggled.connect(self._measure)
        self.measure: MeasurePanel | None = None  # made when first opened
        self._measure_actors: list = []
        self.linework_slot = QHBoxLayout()
        bar.addLayout(self.linework_slot)
        bar.addWidget(button("Open File…", self._open))
        self.export_button = button("Export…", self._export)
        self.export_button.setToolTip("Save the dense cloud, DSM or DTM as a new file.")
        bar.addWidget(self.export_button)
        for b in self.tools.findChildren(QWidget):
            if hasattr(b, "setCheckable"):
                b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space belongs to drawing
        self.first_row.addWidget(self.tools)
        card.body.addLayout(self.first_row)
        card.body.addLayout(self.second_row)
        self.dem_bar = DemBar(state)
        self.dem_bar.hide()
        card.body.addWidget(self.dem_bar)
        self.row = box  # where the Linework panel goes
        self._wrapped = False

        self.plotter = QtInteractor(self)
        self.plotter.set_background(BACKGROUND[0], top=BACKGROUND[1])
        self.controls = Controls(
            self.plotter, points=self._grabbable, surface=self._under_cursor,
            clicked=self._clicked,
            key=self._key_press, may_center=lambda: not self.state.drawing,
            double_clicked=lambda: self.measure.finish() if self.measuring
            else self.state.finish())
        self.controls.frame = self._frame
        self._shade()
        self.plotter.interactor.installEventFilter(self)
        self._hover_timer = QTimer(self, singleShot=True, interval=40)
        self._hover_timer.timeout.connect(self._show_snap)
        self.plotter.renderer.AddObserver("StartEvent", lambda *_: self._update_detail())
        self.plotter.renderer.AddObserver("StartEvent", lambda *_: self._place_info())
        self.split = QSplitter(Qt.Orientation.Vertical)  # the profile goes under the view
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.plotter.interactor)
        card.body.addWidget(self.split, 1)
        if self.profile:
            self.split.addWidget(self.profile.panel)
        self._add_view_buttons()
        self.cloud_panel = cloud_view.CloudPanel(self.plotter.interactor)
        self.cloud_panel.keep_below(self.view_buttons)
        self.cloud_panel.changed.connect(self._view_picked)
        self.cloud_panel.switched.connect(self._hide_classes)
        self.markers = PointMarkers(self.plotter, every_line=False)
        if not self._fixed:
            self.tools_3d = ClassTools(self)
        self._escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.close_card)
        self._escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._escape.setEnabled(False)
        state.points_changed.connect(self._draw_points)

        state.features_changed.connect(self._draw_linework)
        state.products_changed.connect(self._stale)
        state.project_replaced.connect(self._new_project)
        state.products_changed.connect(self._allow_fine)
        self.source.currentIndexChanged.connect(lambda _: self._allow_fine())

    # Fine Detail ---------------------------------------------------------

    def _allow_fine(self) -> None:
        """The button works on a dense cloud made with OpenMVS; its tooltip says why not."""
        why = ("Run Dense Point Cloud first." if not self._has("dense") else
               "Fine Detail needs the OpenMVS engine, set on the Dense Point Cloud card."
               if DenseOptions.of(self.state.project).engine != "openmvs" else
               "Show the Dense Cloud tab first."
               if self.source.currentData() != "dense" else "")
        self.fine_button.setEnabled(not why)
        self.fine_button.setToolTip(why or "Outline curbs and walls to measure them again on "
                                           "the full size photos.")
        if why:
            self.fine_button.setChecked(False)

    def _show_fine(self, on: bool) -> None:
        if on:
            if self.card_open and not self.close_card():
                self.fine_button.setChecked(False)
                return
            if self.fine_panel is None:
                self.fine_panel = FinePanel(self.state)
                self.fine_panel.zoom_requested.connect(self.zoom_to)
                self.fine_panel.drawing.connect(self.plotter.interactor.setFocus)  # for Esc
            if self.dock is not None:
                self.dock.apply()  # the Linework panel makes way
            self.row.addWidget(self.fine_panel)
            self.fine_panel.show()
            self.fine_panel.reload()
        elif self.fine_panel is not None:
            self.fine_panel.hide()
            self.row.removeWidget(self.fine_panel)
            self.state.set_tool(TOOL_PAN)
            if self.dock is not None:
                self.dock.apply()
        self._wrap()

    def zoom_to(self, index: int) -> None:
        if self.model is None:
            return
        corners = self._local(self.state.project.features[index].vertices)
        flat = np.isnan(corners[:, 2])
        corners[flat, 2] = self.model.data.center[2]
        low, high = corners.min(0), corners.max(0)
        centre, size = (low + high) / 2, max(float(np.linalg.norm(high - low)), 1.0)
        camera = self.plotter.camera
        back = np.subtract(camera.position, camera.focal_point)
        back /= max(np.linalg.norm(back), 1e-9)
        camera.focal_point = tuple(centre)
        camera.position = tuple(centre + back * size * 2.0)
        self.plotter.renderer.ResetCameraClippingRange()
        self._update_detail()
        self.plotter.render()

    def _new_project(self):
        self._picked_tab = False
        self.cloud_panel.reset()
        if self.profile:
            self.profile.clear()
        if self.card_open:
            self.card.pending = None
            self.close_card()
        self._stale()

    def _file(self, key: str) -> str:
        """The file a tab shows."""
        products = self.state.project.products
        return dem.current(products) if key == "dem" else getattr(products, key)

    def _has(self, key: str) -> bool:
        path = self._file(key)
        return bool(path) and Path(path).exists()

    def _choose_tab(self) -> None:
        """Grey the tabs with nothing made, and open on the Dense Cloud if there is one."""
        for i, (_, key) in enumerate(SOURCES):
            self.source.set_empty(i, not self._has(key))
        if self._fixed or self._picked_tab:
            return
        key = "dense" if self._has("dense") else "point_cloud"
        self.source.blockSignals(True)
        self.source.setCurrentIndex(self.source.findData(key))
        self.source.blockSignals(False)

    def _add_view_buttons(self) -> None:
        """Top, Front, Side, Fit, EDL and Measure, down the view's top left corner."""
        self.view_buttons = QFrame(self.plotter.interactor, objectName="cloudview")
        # The viewer paints straight to the screen: only a window of its own shows over it.
        self.view_buttons.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.view_buttons.setCursor(Qt.CursorShape.ArrowCursor)
        box = QVBoxLayout(self.view_buttons)
        box.setContentsMargins(6, 6, 6, 6)
        box.setSpacing(4)
        for title, name in (("Top", "top"), ("Front", "front"), ("Side", "side"), ("Fit", "fit")):
            b = button(title, lambda _=False, n=name: self.controls.view(n))
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space belongs to drawing
            box.addWidget(b)
        box.addWidget(cloud_view.rule())
        switches = [self.edl] + ([self.measure_button] if not self._fixed else [])
        for b in switches:
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            box.addWidget(b)
        self.view_buttons.adjustSize()
        self.view_buttons.move(cloud_view.MARGIN, cloud_view.MARGIN)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self._wrap)

    def _wrap(self) -> None:
        panel = self.row.itemAt(self.row.count() - 1).widget() if self.row.count() > 1 else None
        room = self.width() - (panel.width() if panel and panel.isVisible() else 0) - 60
        left = self.source.sizeHint().width()
        if self.profile:
            left += self.profile.button.sizeHint().width() + 8
        wrap = (left + self.tools.sizeHint().width() + 160) > room
        if wrap != self._wrapped:
            self._wrapped = wrap
            (self.second_row if wrap else self.first_row).addWidget(self.tools)

    # Measuring -----------------------------------------------------------

    def _measure(self, on: bool) -> None:
        if on and self.measure is None:
            self.measure = MeasurePanel(self.state, self.plotter.interactor)
            self.measure.changed.connect(self._draw_measure)
            self.measure.dismissed.connect(lambda: self.measure_button.setChecked(False))
        if self.measure is None:
            return
        if on:
            self.measure.open()
            self.plotter.interactor.setFocus()
        else:
            self.measure.hide()
        self._draw_measure()

    @property
    def measuring(self) -> bool:
        return self.measure is not None and self.measure_button.isChecked()

    def _measure_click(self, pos: QPointF) -> None:
        corners = self.measure.corners
        if len(corners) >= 3:  # back on the first corner closes the outline
            first = self._project(self._local(corners[:1]) + self.model.origin)[0]
            if np.hypot(first[0] - pos.x(), first[1] - pos.y()) <= geometry.SNAP_END:
                self.measure.finish()
                return
        at = self.place_at(pos, corners[-1][2] if corners else None)
        if at is not None:
            self.measure.add_corner(*at)

    def _draw_measure(self) -> None:
        for actor in self._measure_actors:
            self._top.RemoveActor(actor)
        self._measure_actors = []
        if self.model is None:
            return
        top = self._top_layer()
        if self.measuring:
            def add(mesh, color, **style):
                actor = pv.Actor(mapper=pv.DataSetMapper(mesh))
                actor.prop.color, actor.prop.lighting = color, False
                for name, value in style.items():
                    setattr(actor.prop, name, value)
                actor.SetPickable(False)
                top.AddActor(actor)
                self._measure_actors.append(actor)

            for i, m in enumerate(self.measure.saved()):
                ring = self._local([*m["outline"], m["outline"][0]])
                add(pv.lines_from_points(ring), "#4dd8ff",
                    line_width=4 if i == self.measure.picked() else 2,
                    render_lines_as_tubes=True)
            drawn = self.measure.corners
            if drawn:
                points = self._local(drawn)
                if len(points) > 1:
                    add(pv.lines_from_points(points), "#4dd8ff", line_width=3,
                        render_lines_as_tubes=True)
                add(pv.PolyData(points), "#4dd8ff", point_size=11, render_points_as_spheres=True)
        self.plotter.render()

    # Model ---------------------------------------------------------------

    def _path(self) -> str:
        return self._file(self.source.currentData())

    def _stale(self):
        self._choose_tab()
        if self.isVisible():
            self.reload()
        else:
            self._loaded = None

    def showEvent(self, event):
        super().showEvent(event)
        self.detail.setValue(self.state.detail)
        self._allow_fine()
        if self.dock is not None:
            self.dock.apply()
        self._choose_tab()
        self._allow_fine()
        if self._loaded != self._path():
            self.reload()
        else:
            if self.model is not None and getattr(self.model, "version", 0) != self._version:
                self._version = self.model.version  # classes changed in the other view
                self._recolor()
            self._draw_points()
            self._draw_linework()

    def reload(self) -> None:
        path = self._path()
        self._loaded = path
        # The same file written again (fine detail, noise filter): stay where the user was.
        stay = self.plotter.camera_position if self.model and path == self._framed else None
        self._remove_model()
        self.plotter.clear()
        self._snap_actors, self._snap, self._depths = [], None, (None, None)
        self._info_actors, self._info_at = [], None
        self.markers.forget()
        tab = self.source.currentData()
        self.dem_bar.setVisible(tab == "dem" and not self._fixed)
        self.export_button.setVisible(tab in EXPORTED)
        self.export_button.setEnabled(bool(path) and Path(path).exists())
        if self._top is not None:
            self._top.RemoveAllViewProps()
        self._overlays = []
        if not path or not Path(path).exists():
            what = self.source.currentText().lower()
            self.info.setText("")
            self.cloud_panel.show_for(None)
            self.plotter.add_text(f"No {what} yet. Process the photos or open a file.",
                                  position="upper_left", font_size=10, color=theme.MUTED)
            self._shade()
            self._attach_tools()
            self._profile_changed()
            return
        model = run_task(self, f"Loading {Path(path).name}", lambda p: _load(path, p))
        if model is None:
            self.cloud_panel.show_for(None)
            self._attach_tools()
            self._profile_changed()
            return
        self.model = model
        if not self._fixed:
            self.state.view_cloud = (path, model)
        self._version = getattr(model, "version", 0)
        self.cloud_panel.show_for(model)
        self.smooth.setEnabled(self.cloud_panel.mode == cloud_view.RGB)
        if model.tiles is None:
            kwargs = {"rgb": True, "scalars": model.rgb} if model.rgb else {"color": "#b8b8b8"}
            kwargs["lighting"] = not model.rgb
            self._actors = [[self.plotter.add_mesh(model.data, reset_camera=False, **kwargs)]]
            self.info.setText(f"{model.total_points:,} vertices")
        else:
            self._add_tiles()
        self._draw_points()
        self._shade()
        self._draw_linework()
        self._draw_measure()
        self.controls.view("fit")
        self._framed = path
        if stay is not None:
            self.plotter.camera_position = stay
        self._attach_tools()
        self._profile_changed()

    def _profile_changed(self, keep_view: bool = False) -> None:
        if self.profile:
            self.profile.refresh(keep_view)

    def _attach_tools(self) -> None:
        if self.tools_3d is not None:
            self.tools_3d.attach()

    def retheme(self) -> None:
        if getattr(self, "plotter", None) is not None:
            self.plotter.set_background(BACKGROUND[0], top=BACKGROUND[1])

    def refresh_points(self, index: np.ndarray) -> None:
        """Draw again the tiles holding points whose class changed."""
        tiles = self.model.tiles
        for i in np.unique(np.searchsorted(tiles.start, index, side="right") - 1):
            self._filled[i] = 0
            self._fill(int(i), int(self._shown[i]))
        self.model.version = self._version = getattr(self.model, "version", 0) + 1
        self._depths = (None, None)
        self.plotter.render()
        self._profile_changed(keep_view=True)

    # Control and check points ------------------------------------------------

    def _draw_points(self) -> None:
        if self.model is None or not self.isVisible():
            return
        tab, project = self.source.currentData(), self.state.project
        entries, poses = [], []
        if tab in MARKED_TABS:
            cams = automark.cameras(project)
            shift = (np.array(project.results.model["origin"]) - self.model.origin if cams
                     else None)
            if tab == "point_cloud":  # the sparse cloud also shows the cameras
                poses = [(R, C + shift) for R, C, _ in cams.values()]
            for p in project.points:
                off = p.role == ROLE_OFF
                seen = ([cams[k][1] + shift for k in p.marks if k in cams]
                        if tab == "point_cloud" and not off else [])
                found = None if off else project.results.points.get(p.name)
                entries.append((p.name, p.role, np.array([p.e, p.n, p.z]) - self.model.origin, seen,
                                None if found is None
                                else np.array(found.computed) - self.model.origin))
        if self.card_open:
            self.markers.selected = self.card.name
        self.markers.set_cameras(poses)
        self.markers.exaggerate = self.exaggerate.isChecked()
        self.markers.set_points(entries, project.crs.unit)
        self.exaggerate.setVisible(tab in MARKED_TABS)
        self.markers.apply()

    def open_point(self, name: str) -> None:
        if self.card is None:
            self.card = PointCard(self.state)
            self.card.setFixedWidth(CARD_WIDTH)
            self.card.closed.connect(self._card_closed)
            self.card.hide()
        if not self.card.show_point(name):
            return
        self._show_info(None)
        if not self.card_open:
            self.card_open = True
            self.fine_button.setChecked(False)
            if self.dock is not None:
                self.dock.apply()  # the Linework panel makes way
            self.row.addWidget(self.card)
            self.card.show()
            self._escape.setEnabled(True)
            self._wrap()
        self.markers.select(name)

    def close_card(self) -> bool:
        """False when an unsaved mark keeps it open."""
        return not self.card_open or self.card.request_close()

    def _card_closed(self) -> None:
        self.card_open = False
        self.card.hide()
        self.row.removeWidget(self.card)
        self._escape.setEnabled(False)
        self.markers.select(None)
        if self.dock is not None:
            self.dock.apply()
        self._wrap()

    def _remove_model(self) -> None:
        for levels in self._actors:
            for actor in levels:
                self.plotter.renderer.RemoveActor(actor)
        self.model, self._actors, self._shown, self._sample = None, [], None, None
        self._spacing, self._shaders = None, []
        self._view_stamp = None

    def _add_tiles(self) -> None:
        """One actor for each level of each tile. Only what is visible reaches the card."""
        model = self.model
        xyz = np.asarray(model.data.points)
        self._sample = xyz[:: max(1, len(xyz) // 200_000)].copy()
        for i in range(len(model.tiles)):
            levels = []
            shader = vtk.vtkOpenGLShaderProperty()  # the code is shared, the values are not
            shader.AddVertexShaderReplacement(cloud_view.SIZE_AT, True, cloud_view.SIZE_SHADER,
                                              False)
            shader.AddFragmentShaderReplacement(cloud_view.SHADER_AT, True, cloud_view.SHADER,
                                                False)
            shader.GetFragmentCustomUniforms().SetUniformi(
                "hiddenClasses", cloud_view.hidden_mask(self.cloud_panel.hidden()))
            for name in ("pointScale", "pointLeast", "pointMost"):
                shader.GetVertexCustomUniforms().SetUniformf(name, 2.0)
            self._shaders.append(shader)
            for k in range(len(pointlod.LEVELS)):
                # With no splat size, this mapper draws plain points and needs no cells.
                mapper = vtk.vtkPointGaussianMapper()
                mapper.SetScaleFactor(0.0)
                mapper.EmissiveOff()
                mapper.StaticOn()
                actor = vtk.vtkActor()
                actor.SetMapper(mapper)
                actor.GetProperty().SetPointSize(2)
                actor.GetProperty().SetLighting(False)
                actor.SetShaderProperty(shader)
                actor.ForceOpaqueOn()  # the fourth colour byte is a class, not a transparency
                actor.SetVisibility(not k)
                self.plotter.renderer.AddActor(actor)
                levels.append(actor)
            self._actors.append(levels)
        self._shown = np.ones(len(model.tiles), int)
        if model.widths is None:
            model.widths = pointlod.widths(xyz, model.tiles)
        self._spacing = model.widths[1]
        self._view_stamp = None
        self._new_colors()

    def _new_colors(self) -> None:
        """Points are handed to an actor only once it is to be drawn, so that opening and
        recolouring cost no more than what is on screen."""
        self._heights = (cloud_view.height_range(self.model)
                         if self.cloud_panel.mode == cloud_view.HEIGHT else None)
        self._filled = np.zeros(len(self.model.tiles), int)  # levels of each tile up to date
        for i in range(len(self.model.tiles)):
            self._fill(i, int(self._shown[i]))

    def _fill(self, i: int, levels: int) -> None:
        model, panel = self.model, self.cloud_panel
        ends = [int(model.tiles.start[i]), *model.tiles.ends(i)]
        for k in range(self._filled[i], levels):
            keep = slice(ends[k], ends[k + 1])
            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(np.asarray(model.data.points)[keep], deep=False))
            data = vtk.vtkPolyData()
            data.SetPoints(points)
            mapper = self._actors[i][k].GetMapper()
            rgb = cloud_view.colors(model, panel.mode, self.smooth.isChecked(), keep,
                                    self._heights)
            rgba = np.empty((keep.stop - keep.start, 4), np.uint8)
            rgba[:, :3] = 184 if rgb is None else rgb  # grey where there is no colour
            code = model.widths[0][keep]
            cls = 31 if model.cls is None else np.minimum(model.cls[keep], 31)
            rgba[:, 3] = cls | (code << 5)
            data.GetPointData().SetScalars(numpy_to_vtk(rgba, deep=True))
            mapper.SetColorModeToDirectScalars()
            mapper.SetInputData(data)
        self._filled[i] = max(self._filled[i], levels)

    def _hide_classes(self) -> None:
        for shader in self._shaders:
            shader.GetFragmentCustomUniforms().SetUniformi(
                "hiddenClasses", cloud_view.hidden_mask(self.cloud_panel.hidden()))
        self._depths = (None, None)  # what is in front has changed
        self.plotter.render()
        self._profile_changed(keep_view=True)

    def _view_picked(self) -> None:
        if self.cloud_panel.mode == cloud_view.MATCH and not self._match_ready():
            self.cloud_panel.choose(cloud_view.RGB)
            return
        self._recolor()

    def _match_ready(self) -> bool:
        """The Photo Match scores of the cloud showing: as saved, or worked out now."""
        model, project = self.model, self.state.project
        if model is None or model.order is None:
            return False
        if model.match is not None:
            return True
        dense = project.products.dense
        if not dense or self._framed is None or Path(self._framed) != Path(dense):
            QMessageBox.information(self, "Photo Match",
                                    "Photo Match works on the project's own dense cloud.")
            return False
        scores = photomatch.load(dense, model.total_points)
        if scores is None:
            def work(progress):
                try:
                    return photomatch.run(project, progress)
                except (OSError, ValueError, MemoryError) as exc:
                    return str(exc) or "There isn't enough memory to compare the photos."

            scores = run_task(self, "Photo Match", work, cancellable=True)
            if isinstance(scores, str):
                QMessageBox.warning(self, "Photo Match", scores)
                return False
            if scores is None:
                return False
        model.match = scores[model.order]
        return True

    def _recolor(self) -> None:
        """New colours, keeping the view."""
        model = self.model
        self.smooth.setEnabled(self.cloud_panel.mode == cloud_view.RGB)
        if model is None or model.tiles is None:
            return
        self._new_colors()
        self._hide_classes()  # which switches count depends on the view; also renders

    # Level of detail -------------------------------------------------------

    def _set_detail(self, value: int) -> None:
        self.state.detail = value
        self.plotter.render()

    def _update_detail(self) -> None:
        """Before each frame: show as much of each tile as its size on screen calls for."""
        if self.model is None or self.model.tiles is None or self._shown is None:
            return
        renderer = self.plotter.renderer
        camera = renderer.GetActiveCamera()
        width, height = renderer.GetSize()
        moving = self.controls.busy
        # Points are sized by the vertex shader.
        self.plotter.render_window.GetState().vtkglEnable(0x8642)  # GL_PROGRAM_POINT_SIZE
        stamp = (camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp(),
                 camera.GetViewAngle(), width, height, self.state.detail, moving,
                 self.size.value())
        if stamp == self._view_stamp or not height:
            return
        self._view_stamp = stamp
        forward = np.array(camera.GetDirectionOfProjection())
        right = np.cross(forward, np.array(camera.GetViewUp()))
        right /= max(np.linalg.norm(right), 1e-12)
        budget, per_pixel = _budget(self.state.detail, moving)
        tiles = self.model.tiles
        focal = height / 2 / np.tan(np.radians(camera.GetViewAngle()) / 2)
        if budget == float("inf"):  # every point, wherever it is
            levels = np.full(len(tiles), len(pointlod.LEVELS))
        else:
            levels = pointlod.choose(tiles, camera.GetPosition(), right, np.cross(right, forward),
                                     forward, focal, width, height, budget, per_pixel)
        for i in np.flatnonzero(levels != self._shown):
            self._fill(i, int(levels[i]))
            for k, actor in enumerate(self._actors[i]):
                actor.SetVisibility(bool(k < levels[i]))
        self._shown = levels
        ratio = self.plotter.interactor.devicePixelRatioF()
        times = self.size.value() / 100
        for shader, wide in zip(self._shaders,
                                pointlod.diameters(tiles, self._spacing, levels) * times * focal):
            uniforms = shader.GetVertexCustomUniforms()
            uniforms.SetUniformf("pointScale", float(wide))
            uniforms.SetUniformf("pointLeast", cloud_view.LEAST * ratio * max(times, 0.75))
            uniforms.SetUniformf("pointMost", cloud_view.MOST * ratio * times)
        self._drawn = sum(tiles.ends(i)[n - 1] - int(tiles.start[i]) for i, n in enumerate(levels))
        total = self.model.total_points
        self.info.setText(f"{total:,} points" if self._drawn == total
                          else f"{total:,} points, drawing {self._drawn / 1e6:.1f}M")

    def _open(self):
        key = self.source.currentData()
        suffixes = ((".tif", ".tiff") if key in ("dsm", "dem") else
                    model3d.MESH_SUFFIXES if key == "mesh" else model3d.CLOUD_SUFFIXES)
        path, _ = QFileDialog.getOpenFileName(
            self, "Open " + self.source.currentText().lower(), "",
            "3D data (" + " ".join("*" + s for s in suffixes) + ")")
        if path:
            setattr(self.state.project.products, key, path)
            self.state.touch(self.state.products_changed)

    def _export(self) -> None:
        tab, source = self.source.currentData(), self._path()
        if not source or not Path(source).exists():
            return
        if tab == "dense":
            self.tools_3d.export_cloud()
            return
        title = f"Export {EXPORTED[tab]}"
        name = f"{self.state.project.name} {EXPORTED[tab]}.tif"
        start = str(Path(self.state.path).parent / name) if self.state.path else name
        path, chosen = QFileDialog.getSaveFileName(
            self, title, start,
            "GeoTIFF (*.tif);;XYZ Points (*.xyz);;LAS Points (*.las);;LAZ Points (*.laz)")
        if not path:
            return
        kind = chosen.split("*.")[-1].rstrip(")") if chosen else "tif"
        if Path(path).suffix.lower() not in (".tif", ".tiff", ".xyz", ".las", ".laz"):
            path = f"{path}.{kind}"
        spacing = 0.0
        if Path(path).suffix.lower() in (".xyz", ".las", ".laz"):
            unit = self.state.project.crs.unit
            spacing, ok = QInputDialog.getDouble(
                self, title, f"Point Spacing ({unit})",
                OrthoOptions.of(self.state.project).grid_spacing, 0.01, 1000.0, 2)
            if not ok:
                return
        self.export_raster_to(source, path, spacing)

    def export_raster_to(self, source: str, path: str, spacing: float = 0.0) -> Path | None:
        """A copy of the DSM or DTM with its world file, or its points every spacing."""
        path = Path(path)
        if path.suffix.lower() not in (".tif", ".tiff", ".xyz", ".las", ".laz"):
            path = path.with_name(f"{path.name}.tif")
        if path.resolve() == Path(source).resolve():
            QMessageBox.warning(self, "Export", "Choose a different name: that is the file "
                                                "being shown.")
            return None

        def work(progress):
            try:
                if path.suffix.lower() in (".tif", ".tiff"):
                    gdal.Translate(str(path), source,
                                   creationOptions=["TILED=YES", "COMPRESS=DEFLATE", "TFW=YES"])
                else:
                    outputs.export_points(source, path, spacing)
            except (OSError, RuntimeError, ValueError, MemoryError) as exc:
                return str(exc)
            return ""

        failed = run_task(self, "Exporting", work)
        if failed:
            QMessageBox.warning(self, "Export", failed)
        if failed != "":
            return None
        self.state.message.emit(f"Exported {path.name}")
        return path

    def _frame(self) -> tuple | None:
        """The sparse cloud has a few stray points far off: frame the site and cameras."""
        if (self.source.currentData() != "point_cloud" or self.model is None
                or self._sample is None):
            return None
        low, high = np.percentile(self._sample, (0.5, 99.5), axis=0)
        cameras = [C for _, C in self.markers.poses]
        if cameras:
            low, high = np.min([low, *cameras], axis=0), np.max([high, *cameras], axis=0)
        return tuple(float(v) for pair in zip(low, high) for v in pair)

    def _shade(self):
        # Eye-dome lighting swallows thin lines, so the sparse cloud goes without it.
        lines = self.source.currentData() == "point_cloud"
        self.edl.setEnabled(not lines)
        # (and it would outline the text shown when there is no model)
        if self.edl.isChecked() and not lines and self.model is not None:
            self.plotter.enable_eye_dome_lighting()
        else:
            self.plotter.disable_eye_dome_lighting()
        self.plotter.render()

    def _resize_points(self, value):
        if self.model is not None and not self.model.is_mesh:
            self.plotter.render()  # _update_detail reads the slider

    # Linework ------------------------------------------------------------

    def _local(self, vertices) -> np.ndarray:
        """World vertices relative to the model, filling missing heights."""
        ground = self.model.origin[2] + self.model.data.center[2]
        out = []
        for e, n, z in vertices:
            if z is None:
                z = self.state.elevation(e, n)
            out.append((e, n, ground if z is None else z))
        return (np.array(out, float) - self.model.origin).astype(np.float32)

    def _draw_linework(self):
        if self.model is None or not self.isVisible():
            return
        top = self._top_layer()
        for actor in self._overlays:
            top.RemoveActor(actor)
        self._overlays = []
        project = self.state.project
        tol = geometry.TOLERANCE[project.crs.unit] * 3

        def add(mesh, color, **style):
            actor = pv.Actor(mapper=pv.DataSetMapper(mesh))
            actor.prop.color, actor.prop.lighting = color, False
            for name, value in style.items():
                setattr(actor.prop, name, value)
            actor.SetPickable(False)
            top.AddActor(actor)
            self._overlays.append(actor)

        def dots(points, color, size):
            add(pv.PolyData(points), color, point_size=size, render_points_as_spheres=True)

        def line(vertices, color, width):
            pts = self._local(vertices)
            if len(pts) > 1:
                add(pv.lines_from_points(pts), color, line_width=width,
                    render_lines_as_tubes=True)

        def text(at, words):
            label = vtk.vtkBillboardTextActor3D()
            label.SetInput(words)
            label.SetPosition(*(float(v) for v in at))
            label.SetDisplayOffset(9, 5)
            label.SetPickable(False)
            style = label.GetTextProperty()
            style.SetFontSize(round(14 * self.plotter.interactor.devicePixelRatioF()))
            style.SetBold(True)
            style.SetColor(1, 1, 1)
            style.SetBackgroundColor(0.05, 0.11, 0.08)
            style.SetBackgroundOpacity(0.75)
            top.AddActor(label)
            self._overlays.append(label)

        for i, f in enumerate(project.features):
            layer = project.layer(f.layer)
            if not project.shown(f):
                continue
            selected = i in self.state.selection
            if f.kind == KIND_POINT:
                dots(self._local(f.vertices), layer.color, 16 if selected else 11)
                if f.vertices[0][2] is not None:
                    text(self._local(f.vertices)[0],
                         geometry.spot_label(f.vertices[0][2], project.crs.unit))
                continue
            line(self._flat_nan(geometry.tessellate(f, tol)[0]), layer.color, 6 if selected else 3)
            if selected and len(self.state.selection) == 1:
                dots(self._local(f.vertices), layer.color, 11)
                if self.state.vertex is not None and self.state.vertex < len(f.vertices):
                    dots(self._local([f.vertices[self.state.vertex]]), "#ffffff", 18)
        for e, n, z in breaklines.crossings(project):
            at = [[e, n, None if np.isnan(z) else z]]
            dots(self._local(at), "#ffcc26", 18)
            text(self._local(at)[0], "! Lines Cross")
        if self.state.draft:
            layer = project.layer(self.state.active_layer)
            color = layer.color if layer else "#ffffff"
            line(self._flat_nan(geometry.tessellate(self.state.draft_shown(), tol)[0]), color, 3)
            mid = self.state.pending_mid
            dots(self._local(self.state.draft + ([mid] if mid else [])), color, 11)
        self.plotter.render()

    def _top_layer(self):
        """A layer drawn over the cloud, so the points a line lies on don't break it up."""
        if self._top is None:
            window = self.plotter.render_window
            self._top = vtk.vtkRenderer()
            self._top.SetLayer(window.GetNumberOfLayers())
            self._top.InteractiveOff()
            window.SetNumberOfLayers(window.GetNumberOfLayers() + 1)
            window.AddRenderer(self._top)
        self._top.SetViewport(self.plotter.renderer.GetViewport())
        self._top.SetActiveCamera(self.plotter.renderer.GetActiveCamera())
        return self._top

    @staticmethod
    def _flat_nan(points) -> list:
        return [[e, n, None if np.isnan(z) else z] for e, n, z in points]

    # Picking -------------------------------------------------------------

    def _depth_point(self, pos: QPointF, exact: bool = False) -> np.ndarray | None:
        """What is drawn at or near the cursor, from the depth buffer.

        exact takes the pixel closest to the cursor, for clicks. Otherwise the thing
        nearest the eye within a few pixels wins, which is what a drag should hold.
        """
        widget = self.plotter.interactor
        ratio = widget.devicePixelRatioF()
        x, y = int(pos.x() * ratio), int((widget.height() - pos.y()) * ratio - 1)
        renderer, window = self.plotter.renderer, self.plotter.render_window
        if self._top is not None:  # linework must not be picked as surface
            self._top.DrawOff()
        self.markers.solid(False)  # nor the camera lines
        # Nor anything drawn flat on the screen (the outline being drawn, marks): it would
        # read as something right in front of the eye and throw the pick far away.
        flat, found2d = renderer.GetActors2D(), []
        flat.InitTraversal()
        for _ in range(flat.GetNumberOfItems()):
            actor = flat.GetNextActor2D()
            if actor.GetVisibility():
                actor.VisibilityOff()
                found2d.append(actor)
        window.SwapBuffersOff()
        self.plotter.render()
        width, height = window.GetSize()
        found = None
        for reach in (round(5 * ratio), round(45 * ratio)):
            x0, y0 = max(x - reach, 0), max(y - reach, 0)
            x1, y1 = min(x + reach, width - 1), min(y + reach, height - 1)
            if x1 < x0 or y1 < y0:
                break
            values = vtk.vtkFloatArray()
            window.GetZbufferData(x0, y0, x1, y1, values)
            depth = vtk_to_numpy(values).reshape(y1 - y0 + 1, x1 - x0 + 1)
            rows, cols = np.nonzero(depth < 1.0)
            if len(rows):
                if not exact and reach <= round(5 * ratio):
                    best = np.argmin(depth[rows, cols])
                else:  # a gap: the closest on screen
                    best = np.argmin((cols + x0 - x) ** 2 + (rows + y0 - y) ** 2)
                renderer.SetDisplayPoint(float(cols[best] + x0), float(rows[best] + y0),
                                         float(depth[rows[best], cols[best]]))
                renderer.DisplayToWorld()
                at = np.array(renderer.GetWorldPoint())
                found = at[:3] / at[3]
                break
        window.SwapBuffersOn()
        for actor in found2d:
            actor.VisibilityOn()
        self.markers.solid(True)
        if self._top is not None:
            self._top.DrawOn()
        self.plotter.render()
        return found

    # Snapping --------------------------------------------------------------

    # Dragging vertices -----------------------------------------------------

    def _vertices(self) -> tuple[str, list]:
        """The vertices that can be dragged: the line being drawn, or the one selected."""
        state = self.state
        if state.drawing and state.draft:
            return "draft", state.draft
        if (state.tool == TOOL_SELECT and len(state.selection) == 1
                and state.selected is not None and state.selected < len(state.project.features)):
            f = state.project.features[state.selected]
            layer = state.project.layer(f.layer)
            if state.project.shown(f) and not layer.locked:
                return "line", f.vertices
        return "", []

    def _on_plane(self, pos: QPointF, z: float) -> list | None:
        """Where the ray under the cursor meets the height z, in world coordinates."""
        renderer, widget = self.plotter.renderer, self.plotter.interactor
        ratio = widget.devicePixelRatioF()
        ends = []
        for depth in (0.0, 1.0):
            renderer.SetDisplayPoint(pos.x() * ratio, (widget.height() - pos.y()) * ratio, depth)
            renderer.DisplayToWorld()
            at = np.array(renderer.GetWorldPoint())
            ends.append(at[:3] / at[3] + self.model.origin)
        step = ends[1] - ends[0]
        if abs(step[2]) < 1e-9:
            return None
        t = (z - ends[0][2]) / step[2]
        return [float(v) for v in ends[0] + step * t] if t > 0 else None

    def _drag_vertex(self, event) -> bool:
        """Press on a vertex and move to drag it; a press without a move is still a click."""
        kind, grab = event.type(), self._grab
        if (kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton
                and not event.modifiers() and self.model is not None
                and not (self.tools_3d is not None and self.tools_3d.drawing)):
            what, vertices = self._vertices()
            if not vertices:
                return False
            pos = event.position()
            at = self._screen(vertices)
            apart = np.hypot(at[:, 0] - pos.x(), at[:, 1] - pos.y())
            if apart.min() > 10:
                return False
            k = int(apart.argmin())
            z = vertices[k][2]
            z = float(self.model.origin[2] + self.model.data.center[2]) if z is None else z
            self.plotter.interactor.setFocus()
            self._grab = {"what": what, "k": k, "z": z, "press": pos, "moved": False,
                          "before": list(vertices[k]), "feature": self.state.selected}
            return True
        if grab is None:
            return False
        if kind == QEvent.Type.MouseMove:
            pos = event.position()
            if not grab["moved"] and (pos - grab["press"]).manhattanLength() <= 4:
                return True
            what, vertices = self._vertices()
            if what != grab["what"] or grab["k"] >= len(vertices):
                self._grab = None
                return True
            if not grab["moved"] and what == "line":
                self.state.remember()
            grab["moved"] = True
            at = self._on_plane(pos, grab["z"])
            if at is not None:
                vertices[grab["k"]] = [at[0], at[1], grab["before"][2]]
                self._draw_linework()
                self.plotter.render()
            return True
        if kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            self._grab = None
            if grab["moved"]:
                self._drop_vertex(grab, event.position())
            else:
                self._clicked(event.position(), Qt.MouseButton.LeftButton)
            return True
        return kind == QEvent.Type.MouseButtonDblClick

    def _drop_vertex(self, grab: dict, pos: QPointF) -> None:
        """Give the dragged vertex the height of what it was dropped on, or put it back."""
        what, vertices = self._vertices()
        k = grab["k"]
        if what != grab["what"] or k >= len(vertices):
            return
        skip = grab["feature"] if what == "line" else None
        snap = self._line_snap(pos, skip=skip)
        if snap and snap[0] == "start":  # its own first point
            snap = None
        if what == "draft" and self.state.tool == KIND_POLYGON:
            world, source = self.place_at(pos, grab["before"][2]), ""
        elif snap and snap[1][2] is not None:
            world, source = [float(v) for v in snap[1]], "line"
        else:
            found, source = self._surface_point(pos), self._height_source()
            world = None if found is None else [float(v) for v in found]
            if world is not None and snap:
                world = [*snap[1][:2], world[2]]
        if world is None:
            vertices[k] = grab["before"]
            self.state.message.emit("Nothing there, so the point wasn't moved.")
            if what == "line":
                self.state.undo()
            else:
                self.state.features_changed.emit()
            return
        if what == "line":
            geometry.set_vertex(self.state.project.features[grab["feature"]], k, world, source)
            self.state.vertex = k
            self.state.touch(self.state.features_changed)
            self._show_info(world)
        else:
            vertices[k] = world
            self.state.draft_sources[k] = source
            self.state.features_changed.emit()
        self.state.warn_step(world[0], world[1], source)

    def eventFilter(self, obj, event):
        kind = event.type()
        if self._drag_vertex(event):
            return True
        if (kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress)
                and event.key() == Qt.Key.Key_Escape and self._info_at is not None):
            self._show_info(None)
        if kind == QEvent.Type.Resize and self.cloud_panel.isVisible():
            self.cloud_panel.place()
        if kind == QEvent.Type.Resize and self.measure is not None:
            self.measure.place()
        if kind == QEvent.Type.MouseMove and not event.buttons():
            self._hover = event.position()
            if self.profile:
                self.profile.hover(event.position())
            if self.state.drawing and not self._hover_timer.isActive():
                self._hover_timer.start()
        elif kind in (QEvent.Type.Leave, QEvent.Type.Wheel, QEvent.Type.MouseButtonPress):
            self._hover_timer.stop()
            if self._snap_actors:
                self._snap = None
                self._mark_snap()
        return False

    def _project(self, world: np.ndarray) -> np.ndarray:
        """Screen rows (x, y in widget pixels, divisor) of world rows, nan height as ground."""
        renderer = self.plotter.renderer
        widget = self.plotter.interactor
        width, height = self.plotter.render_window.GetSize()
        matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(
            renderer.GetTiledAspectRatio(), -1, 1)
        m = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        ground = self.model.origin[2] + self.model.data.center[2]
        at = np.c_[world, np.ones(len(world))]
        at[:, 2] = np.where(np.isnan(at[:, 2]), ground, at[:, 2])
        at[:, :3] -= self.model.origin
        clip = at @ m.T
        w = np.maximum(clip[:, 3], 1e-9)
        ratio = widget.devicePixelRatioF()
        x = (clip[:, 0] / w + 1) / 2 * width / ratio
        y = widget.height() - (clip[:, 1] / w + 1) / 2 * height / ratio
        return np.c_[x, y, w]

    def _line_snap(self, pos: QPointF, skip: int | None = None):
        return line_snap(self.state, (pos.x(), pos.y()), self._project, skip)

    def _whole_depth(self) -> np.ndarray:
        """Depth of everything but the linework, read once for each view."""
        camera, window = self.plotter.renderer.GetActiveCamera(), self.plotter.render_window
        stamp = (camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp(),
                 camera.GetViewAngle(), tuple(window.GetSize()), self.state.detail)
        if stamp != self._depths[0]:
            if self._top is not None:
                self._top.DrawOff()
            self.markers.solid(False)
            window.SwapBuffersOff()  # the frame without lines is never shown
            self.plotter.render()
            width, height = window.GetSize()
            values = vtk.vtkFloatArray()
            window.GetZbufferData(0, 0, width - 1, height - 1, values)
            window.SwapBuffersOn()
            self.markers.solid(True)
            if self._top is not None:
                self._top.DrawOn()
            self._depths = stamp, vtk_to_numpy(values).reshape(height, width).copy()
        return self._depths[1]

    def _hover_point(self, pos: QPointF) -> np.ndarray | None:
        depth = self._whole_depth()
        widget = self.plotter.interactor
        ratio = widget.devicePixelRatioF()
        x, y = int(pos.x() * ratio), int((widget.height() - pos.y()) * ratio - 1)
        for reach in (round(5 * ratio), round(45 * ratio)):
            x0, y0 = max(x - reach, 0), max(y - reach, 0)
            part = depth[y0:y + reach + 1, x0:x + reach + 1]
            rows, cols = np.nonzero(part < 1.0)
            if len(rows):
                best = np.argmin((cols + x0 - x) ** 2 + (rows + y0 - y) ** 2)
                renderer = self.plotter.renderer
                renderer.SetDisplayPoint(float(cols[best] + x0), float(rows[best] + y0),
                                         float(part[rows[best], cols[best]]))
                renderer.DisplayToWorld()
                at = np.array(renderer.GetWorldPoint())
                local = at[:3] / at[3]
                if not self.model.is_mesh:
                    local = self._nearest(local)
                return local + self.model.origin
        return None

    def _show_snap(self) -> None:
        self._snap = None
        if (self.model is not None and self._hover is not None and self.state.drawing
                and not self.controls.busy):
            found = self._line_snap(self._hover)
            if found:
                self._snap = ("end" if found[0] == "start" else found[0]), found[1]
            elif self.state.tool != KIND_POLYGON:  # an outline has no cloud snap
                world = self._hover_point(self._hover)
                if world is not None:
                    self._snap = "cloud", [float(v) for v in world]
        self._mark_snap()

    def _rubber(self) -> list:
        """Screen strokes that follow the cursor while an outline is drawn: from its last
        corner to the cursor, and a ring on the first corner once it can be closed there."""
        draft = self.state.draft
        if (self.state.tool != KIND_POLYGON or not draft or self._hover is None
                or self.model is None or self.controls.busy):
            return []
        rows = np.array([[np.nan if v is None else v for v in p] for p in (draft[0], draft[-1])])
        first, last = self._project(rows)[:, :2]
        closing = self._snap is not None and self._snap[0] == "end" and len(draft) >= 3
        to = first if closing else (self._hover.x(), self._hover.y())
        ratio = self.plotter.interactor.devicePixelRatioF()
        height = self.plotter.interactor.height()

        def flip(x, y):
            return x * ratio, (height - y) * ratio

        cells = [[flip(*last), flip(*to)]]
        if len(draft) >= 3:
            x, y = flip(*first)
            radius = (geometry.SNAP_END if closing else 5) * ratio
            cells.append([(x + radius * np.cos(a), y + radius * np.sin(a))
                          for a in np.linspace(0, 2 * np.pi, 25)])
        return cells

    def _mark_snap(self) -> None:
        renderer = self.plotter.renderer
        for actor in self._snap_actors:
            renderer.RemoveViewProp(actor)
        self._snap_actors = []
        rubbed = 0
        cells = self._rubber()
        if cells:
            layer = self.state.project.layer(self.state.active_layer)
            ratio = self.plotter.interactor.devicePixelRatioF()
            for color, width in (("#000000", 4), (layer.color if layer else "#ffffff", 2)):
                actor = screen_lines(cells, color, width * ratio)
                renderer.AddViewProp(actor)
                self._snap_actors.append(actor)
            rubbed = len(self._snap_actors)
        if (self._snap is not None and self.model is not None
                and self.state.tool != KIND_POLYGON):  # an outline shows a ring instead
            kind, world = self._snap
            x, y, _ = self._project(np.array([[np.nan if v is None else v for v in world]]))[0]
            ratio = self.plotter.interactor.devicePixelRatioF()
            at = x * ratio, (self.plotter.interactor.height() - y) * ratio
            cells = [[(a * ratio, -b * ratio) for a, b in cell] for cell in geometry.marker(kind)]
            for color, width in (("#000000", 5), (MARK, 2.5)):
                actor = screen_lines(cells, color, width * ratio)
                actor.SetPosition(*at)
                self._snap_actors.append(actor)
            text = geometry.SNAP_NAMES[kind]
            if kind == "cloud":
                text += f" El. {world[2]:,.2f}"
            label = vtk.vtkTextActor()
            label.SetInput(f" {text} ")
            style = label.GetTextProperty()
            style.SetFontSize(round(14 * ratio))
            style.SetBold(True)
            style.SetColor(1, 1, 1)
            style.SetBackgroundColor(0.05, 0.11, 0.08)
            style.SetBackgroundOpacity(0.9)
            label.SetPosition(at[0] + 14 * ratio, at[1] - 26 * ratio)
            self._snap_actors.append(label)
            for actor in self._snap_actors[rubbed:]:
                renderer.AddViewProp(actor)
        self.plotter.render()

    # Coordinates of a click ------------------------------------------------

    def _show_info(self, world) -> None:
        """Label a clicked point with its northing, easting and elevation."""
        renderer = self.plotter.renderer
        for actor in self._info_actors:
            renderer.RemoveViewProp(actor)
        self._info_actors, self._info_at = [], None
        if world is not None and self.model is not None:
            e, n, z = (None if v is None else float(v) for v in world)
            d = self.state.project.crs.decimals
            text = "\n".join(f" {name}: {'-' if v is None else format(v, f',.{d}f')} "
                             for name, v in (("N", n), ("E", e), ("Z", z)))
            self._info_at = np.array([e, n, np.nan if z is None else z])
            ratio = self.plotter.interactor.devicePixelRatioF()
            cells = [[(a * ratio, b * ratio) for a, b in cell]
                     for cell in ([(-7, 0), (7, 0)], [(0, -7), (0, 7)])]
            for color, width in (("#000000", 5), ("#ffffff", 2)):
                self._info_actors.append(screen_lines(cells, color, width * ratio))
            label = vtk.vtkTextActor()
            label.SetInput(text)
            style = label.GetTextProperty()
            style.SetFontSize(round(15 * ratio))
            style.SetBold(True)
            style.SetColor(1, 1, 1)
            style.SetBackgroundColor(0.05, 0.11, 0.08)
            style.SetBackgroundOpacity(0.9)
            style.SetLineSpacing(1.2)
            self._info_actors.append(label)
            for actor in self._info_actors:
                renderer.AddViewProp(actor)
            self._place_info()
        self.plotter.render()

    def _place_info(self) -> None:
        """Keep the label on its point as the view moves."""
        if self._info_at is None or self.model is None:
            return
        x, y, _ = self._project(self._info_at[None])[0]
        ratio = self.plotter.interactor.devicePixelRatioF()
        at = x * ratio, (self.plotter.interactor.height() - y) * ratio
        *cross, label = self._info_actors
        for actor in cross:
            actor.SetPosition(*at)
        label.SetPosition(at[0] + 12 * ratio, at[1] + 10 * ratio)

    def _surface_point(self, pos: QPointF) -> np.ndarray | None:
        """World position under the cursor; on a cloud, a measured point."""
        local = self._depth_point(pos, exact=True)
        if local is None:
            return None
        if not self.model.is_mesh:
            local = self._nearest(local)
        return local + self.model.origin

    def place_at(self, pos: QPointF, level: float | None = None) -> list | None:
        """A corner of an outline exactly under the cursor, never moved onto a point.

        Its height is that of what is drawn there, or in a gap level (world), or the
        middle of the model."""
        found = self._surface_point(pos)
        if found is not None:
            level = float(found[2])
        elif level is None:
            level = float(self.model.origin[2] + self.model.data.center[2])
        at = self._on_plane(pos, level)
        if at is None and found is not None:  # looking level: the ray never meets the plane
            at = [float(v) for v in found]
        return at

    def _height_source(self) -> str:
        """What a click here reads its elevation from: a key of core.linework.SOURCES."""
        if self.model is None:
            return ""
        if self.model.is_mesh:
            return "surface"
        return "cloud" if self._loaded == self.state.project.products.dense else "sparse"

    def _nearest(self, at: np.ndarray) -> np.ndarray:
        """The loaded point closest to a place, searching only the tiles around it."""
        tiles, xyz = self.model.tiles, np.asarray(self.model.data.points)
        apart = np.linalg.norm(np.maximum(np.maximum(tiles.low - at, at - tiles.high), 0), axis=1)
        best, found = np.inf, at
        for i in np.argsort(apart):
            if apart[i] >= best:
                break
            part = xyz[tiles.start[i]:tiles.start[i + 1]]
            drawn = cloud_view.shown(self.model, self.cloud_panel.hidden(),
                                     slice(tiles.start[i], tiles.start[i + 1]))
            if drawn is not None:  # not a point of a class turned off
                part = part[drawn]
                if not len(part):
                    continue
            d = ((part - at.astype(np.float32)) ** 2).sum(axis=1)
            k = int(d.argmin())
            if np.sqrt(d[k]) < best:
                best, found = float(np.sqrt(d[k])), np.array(part[k], float)
        return found

    def _screen(self, vertices) -> np.ndarray:
        """Widget positions (logical pixels) of world vertices."""
        renderer = self.plotter.renderer
        ratio = self.plotter.interactor.devicePixelRatioF()
        height = self.plotter.interactor.height()
        out = []
        for at in self._local(vertices):
            renderer.SetWorldPoint(float(at[0]), float(at[1]), float(at[2]), 1.0)
            renderer.WorldToDisplay()
            x, y, _ = renderer.GetDisplayPoint()
            out.append((x / ratio, height - y / ratio))
        return np.array(out)

    def _vertex_at(self, pos: QPointF) -> int | None:
        i = self.state.selected
        if i is None or i >= len(self.state.project.features):
            return None
        at = self._screen(self.state.project.features[i].vertices)
        apart = np.hypot(at[:, 0] - pos.x(), at[:, 1] - pos.y())
        return int(apart.argmin()) if apart.min() <= 10 else None

    def _feature_at(self, pos: QPointF) -> int | None:
        best, found = 9.0, None
        target = np.array([pos.x(), pos.y()])
        for i, f in enumerate(self.state.project.features):
            if not self.state.project.shown(f):
                continue
            tol = geometry.TOLERANCE[self.state.project.crs.unit] * 10
            pts = self._screen(self._flat_nan(geometry.tessellate(f, tol)[0]))
            for a, b in zip(pts, pts[1:] if len(pts) > 1 else pts):
                ab = b - a
                t = np.clip(np.dot(target - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
                d = np.linalg.norm(target - (a + t * ab))
                if d < best:
                    best, found = d, i
        return found

    def _grabbable(self):
        return self._sample  # only used where nothing is drawn near the cursor

    def _under_cursor(self, pos: QPointF) -> np.ndarray | None:
        if self.model is None:
            return None
        return self._depth_point(pos)

    def _key_press(self, event) -> bool:
        if self.measuring:
            keys = {Qt.Key.Key_Return: self.measure.finish, Qt.Key.Key_Enter: self.measure.finish,
                    Qt.Key.Key_Space: self.measure.finish, Qt.Key.Key_Escape: self.measure.escape,
                    Qt.Key.Key_Backspace: self.measure.step_back}
            if event.key() in keys:
                keys[event.key()]()
                return True
        if (event.key() == Qt.Key.Key_Escape and self.profile and not self.state.drawing
                and self.profile.leave()):
            return True
        actions = {Qt.Key.Key_Return: self.state.finish, Qt.Key.Key_Enter: self.state.finish,
                   Qt.Key.Key_Space: self.state.finish,
                   Qt.Key.Key_Escape: self.state.cancel,
                   Qt.Key.Key_Backspace: self.state.undo_vertex}
        if event.key() in actions:
            actions[event.key()]()
            return True
        return False

    def _clicked(self, pos: QPointF, button, modifiers=None) -> None:
        if self.model is None:
            return
        if self.measuring:
            if button == Qt.MouseButton.LeftButton:
                self._measure_click(pos)
            else:
                self.measure.finish()
            return
        if self.tools_3d is not None and self.tools_3d.drawing:  # corners of an area
            if button == Qt.MouseButton.LeftButton:
                self.tools_3d.add_corner(pos)
            return
        if self.profile and self.profile.open and not self.state.drawing:
            if button == Qt.MouseButton.LeftButton:  # the two ends of a profile
                self.profile.click(pos)
                return
            if self.profile.started:
                self.profile.cancel()
                return
        if button == Qt.MouseButton.RightButton:
            line = self._feature_at(pos) if self.state.tool == TOOL_SELECT else None
            if line is not None and line in self.state.selection:
                self.line_menu.emit("lines", line, self.plotter.interactor.mapToGlobal(pos.toPoint()))
            elif self.state.tool == KIND_POLYGON and self.state.draft:
                self.state.undo_vertex()  # an outline is closed on its first corner
            else:
                self.state.finish()
        elif button == Qt.MouseButton.LeftButton:
            move = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
            self._click(pos, move)

    def _place_vertex(self, pos: QPointF) -> list | None:
        """Add a point to the line being drawn; returns where it went."""
        snap = self._line_snap(pos)
        if snap and snap[0] == "start":
            self.state.close_draft()
            return None
        if self.state.tool == KIND_POLYGON:
            last = self.state.draft[-1][2] if self.state.draft else None
            at, source = self.place_at(pos, last), ""
            if at is None:
                return None
        elif snap and snap[1][2] is not None:  # the line's own place, so they meet
            at, source = snap[1], "line"
        else:
            source = self._height_source()
            world = self._surface_point(pos)
            if world is None:
                self.state.message.emit("Nothing to click there.")
                return None
            at = [*snap[1][:2], float(world[2])] if snap else [float(v) for v in world]
        self.state.add_vertex(*at, source)
        return at

    def _click(self, pos: QPointF, move: bool = False):
        name = None if self.state.drawing or move else self.markers.at(pos)
        if name:
            self.open_point(name)
        elif self.state.drawing:
            placed = self._place_vertex(pos)
            self._show_info(None if self.state.tool == KIND_POLYGON else placed)
        elif self.state.tool == TOOL_SELECT:
            if move and self.state.vertex is not None:  # Ctrl+click moves the picked point
                snap = self._line_snap(pos, skip=self.state.selected)
                if snap and snap[1][2] is not None:
                    world, source = snap[1], "line"
                else:
                    world, source = self._surface_point(pos), self._height_source()
                f = self.state.current()
                if world is not None and f is not None:
                    def place(k=self.state.vertex):
                        geometry.set_vertex(f, k, [float(v) for v in world], source)
                    self.state.edit(place)
                return
            vertex = self._vertex_at(pos) if len(self.state.selection) == 1 else None
            if move:  # Ctrl+click adds to the selection
                line = self._feature_at(pos)
                if line is not None:
                    self.state.toggle(line)
            elif vertex is not None:
                self.state.select(self.state.selected, vertex)
                self._show_info(self.state.project.features[self.state.selected].vertices[vertex])
            else:
                line = self._feature_at(pos)
                self.state.select(line)
                self._show_info(None if line is not None else self._surface_point(pos))
        else:  # no tool, such as with the Linework panel hidden
            self._show_info(self._surface_point(pos))

    def shutdown(self):
        self.plotter.close()
