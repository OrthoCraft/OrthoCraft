"""The Linework panel beside the orthomosaic and 3D views: draw and edit breaklines."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox,
                               QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMenu, QMessageBox, QPushButton, QScrollArea,
                               QAbstractButton, QAbstractItemView, QVBoxLayout, QWidget,
                               QWidgetAction)

from photogrammetry.core import classes
from photogrammetry.core import dxf, featureline, linework as geometry
from photogrammetry.core.heights import CloudHeights, LoadedHeights
from photogrammetry.core.project import KIND_LINE, KIND_POINT, KIND_POLYGON, Layer

from .new_project_dialog import settings
from .state import TOOL_ARC, TOOL_CURVE, TOOL_PAN, TOOL_SELECT, TOOL_TRACE, AppState
from .widgets import Card, ChipRow, OnOff, button, chip, muted, rule
from .workers import run_task

TOOLS = ((TOOL_SELECT, "Select"), (KIND_LINE, "Line"), (TOOL_CURVE, "Fit Curve"),
         (TOOL_ARC, "Arc"), (KIND_POINT, "Spot Elevation"), (TOOL_TRACE, "Trace Edge"))
HINTS = {
    TOOL_SELECT: "Click a line, then one of its points. On the orthomosaic, drag a point to move "
                 "it and right-click a handle for more. In the point cloud, Ctrl+click moves the "
                 "picked point.",
    KIND_LINE: "Click to add points. Space, Enter or double-click finishes the line.",
    TOOL_CURVE: "Click along the curve, closer together where it is tighter. Double-click to "
                "finish (or Space). Switch to Line for the straight parts.",
    TOOL_ARC: "Click the start, a point on the arc, then its end. Double-click to finish.",
    KIND_POINT: "Click to place a spot elevation.",
}


def swatch(color: str) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(QColor(color))
    return QIcon(pix)


def _danger_action(menu: QMenu, text: str, slot, enabled: bool) -> None:
    """A menu entry in red. A style sheet can't colour one entry, so it is a button."""
    action = QWidgetAction(menu)
    action.setText(text)
    b = QPushButton(text, objectName="menudanger")
    b.setEnabled(enabled)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.clicked.connect(lambda: (menu.close(), action.trigger()))
    action.setDefaultWidget(b)
    action.setEnabled(enabled)
    action.triggered.connect(lambda _=False: slot())
    menu.addAction(action)


def _row(*widgets) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(6)
    for w in widgets:
        row.addWidget(w, 1)
    return row


class LineworkPanel(QWidget):
    """One panel for both views, moved to whichever page is showing."""

    shown_changed = Signal()
    drawn_on = Signal()  # a tool was picked; the view should take the keys

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self._heights_for = ""
        self._traced = ("", None)  # the cloud opened for Trace Edge
        self._opening = False
        self.shown = settings().value("linework/shown", True, bool)
        state.snap_lines = settings().value("linework/snap_lines", True, bool)
        self.setFixedWidth(330)
        self._build()
        for b in self.findChildren(QAbstractButton):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space belongs to drawing

        state.features_changed.connect(self.refresh)
        state.project_replaced.connect(self._reload)
        state.products_changed.connect(self._reload)
        state.release_files.connect(self._drop_cloud)
        state.project_replaced.connect(self._drop_cloud)

    def set_shown(self, on: bool) -> None:
        self.shown = on
        settings().setValue("linework/shown", on)
        self.shown_changed.emit()

    # The panel -------------------------------------------------------------

    def _build(self) -> None:
        panel = Card("Linework")
        column = panel.body
        column.setSpacing(6)

        row = QHBoxLayout()
        row.addWidget(muted("Layer"))
        self.layer = QComboBox()
        self.layer.activated.connect(self._pick_layer)
        row.addWidget(self.layer, 1)
        more = QPushButton("More ▾")
        more.clicked.connect(lambda: self._layer_menu(more))
        row.addWidget(more)
        column.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Snap to Point Cloud"), 1)
        self.snap = OnOff()
        self.snap.setChecked(True)
        self.snap.setToolTip("Takes each point's elevation from the Dense Point Cloud, and "
                             "refuses places with no measured points.\nOff: the surface model.")
        self.snap.toggled.connect(self._set_snap)
        row.addWidget(self.snap)
        column.addLayout(row)
        self.snap_note = muted()
        column.addWidget(self.snap_note)
        row = QHBoxLayout()
        row.addWidget(QLabel("Snap to Lines"), 1)
        self.snap_to_lines = OnOff()
        self.snap_to_lines.setChecked(self.state.snap_lines)
        self.snap_to_lines.setToolTip("Jumps to the end of a line near the cursor, else to the "
                                      "nearest spot on one. F3 turns it on and off.")
        self.snap_to_lines.toggled.connect(self._set_snap_lines)
        row.addWidget(self.snap_to_lines)
        column.addLayout(row)
        column.addWidget(rule())

        column.addWidget(QLabel("<b>Draw</b>"))
        self.tools = {}
        for key, title in TOOLS:
            b = chip(title)
            b.setAutoExclusive(False)
            b.clicked.connect(lambda _=False, k=key: self._tool(k))
            self.tools[key] = b
        column.addLayout(_row(self.tools[TOOL_SELECT], self.tools[KIND_LINE],
                              self.tools[TOOL_ARC]))
        column.addLayout(_row(self.tools[TOOL_CURVE], self.tools[KIND_POINT]))
        column.addWidget(self.tools[TOOL_TRACE])
        self.tools[TOOL_TRACE].setToolTip("Follows curbs and walls through the Dense Point Cloud "
                                          "as you move along them.")
        self.trace_lines = ChipRow((("Single Line", "single"), ("Multi Line", "multi")))
        self.trace_lines.setToolTip("Single Line follows one edge. Multi Line follows several "
                                    "at once, such as the bottom, face, back and foot of a wall.")
        for chip_ in self.trace_lines.findChildren(QAbstractButton):
            chip_.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.trace_lines.picked.connect(self._trace_lines)
        column.addWidget(self.trace_lines)
        self.hint = muted()
        column.addWidget(self.hint)
        column.addWidget(rule())

        column.addWidget(QLabel("<b>Edit</b>"))
        self.join = button("Join", self._join)
        self.join.setToolTip("Joins the selected line to one that ends within 1 ft of it.")
        self.break_ = button("Break", self._break)
        self.break_.setToolTip("Cuts the selected line at the picked point.")
        self.close_ = button("Close", self._close)
        self.add_point = button("Add Point", self._add_point)
        self.add_point.setToolTip("Adds a point half way to the next one after the picked point.")
        self.delete = button("Delete", self._delete)
        self.delete.setToolTip("Deletes the picked point, or the whole line if no point is picked.")
        self.to_curve = button("Fit Curve", lambda: self._shape("curve"))
        self.to_curve.setToolTip("Runs a smooth curve through the whole selected line.")
        self.to_arc = button("To Arc", self._to_arc)
        self.to_arc.setToolTip("Turns the piece after the picked point into an arc.")
        self.to_line = button("Straighten", lambda: self._shape(None))
        self.to_line.setToolTip("Makes the piece after the picked point straight, or the whole "
                                "line if no point is picked.")
        self.undo = button("Undo", self.state.undo)
        self.redo = button("Redo", self.state.redo)
        column.addLayout(_row(self.join, self.break_, self.close_))
        column.addLayout(_row(self.add_point, self.delete))
        column.addLayout(_row(self.to_curve, self.to_arc, self.to_line))
        column.addLayout(_row(self.undo, self.redo))
        column.addWidget(rule())

        self.point_box = QWidget()
        grid = QGridLayout(self.point_box)
        grid.setContentsMargins(0, 0, 0, 0)
        self.point_title = QLabel()
        grid.addWidget(self.point_title, 0, 0, 1, 2)
        self.northing, self.easting = QLabel(), QLabel()
        self.elevation = QLineEdit()
        self.elevation.editingFinished.connect(self._type_elevation)
        self.source = QLabel()
        self.source.setToolTip("Where this elevation was read from. Lines drawn before the app "
                               "kept track say Not recorded.")
        for i, (name, widget) in enumerate((("Northing", self.northing), ("Easting", self.easting),
                                            ("Elevation", self.elevation),
                                            ("Read From", self.source)), 1):
            grid.addWidget(muted(name), i, 0)
            grid.addWidget(widget, i, 1)
        grid.addWidget(rule(), 5, 0, 1, 2)
        column.addWidget(self.point_box)

        column.addWidget(QLabel("<b>Offset</b>"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        self.distance = QLineEdit("0.01")
        self.rise = QLineEdit("-0.25")
        self.side = QComboBox()
        self.side.addItems(["Left", "Right"])
        self.side.setToolTip("As seen walking the line from its first point.")
        self.distance_label, self.rise_label = muted("Distance"), muted("Height")
        for i, (label, widget) in enumerate(((self.distance_label, self.distance),
                                             (self.rise_label, self.rise),
                                             (muted("Side"), self.side))):
            grid.addWidget(label, 0, i)
            grid.addWidget(widget, 1, i)
            grid.setColumnStretch(i, 1)
        column.addLayout(grid)
        self.offset = button("Offset Selected Line", self._offset)
        column.addWidget(self.offset)
        column.addWidget(rule())

        column.addWidget(QLabel("<b>Lines</b>"))
        self.lines = QListWidget()
        self.lines.setMinimumHeight(96)
        self.lines.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.lines.itemSelectionChanged.connect(self._pick_lines)
        self.lines.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.lines.customContextMenuRequested.connect(self._list_menu)
        column.addWidget(self.lines, 1)

        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(panel)
        # Export stays in view however far the tools are scrolled.
        stack = QVBoxLayout(self)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.addWidget(area, 1)
        stack.addWidget(button("Export…", self.export, primary=True))

    # Showing ---------------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        self._reload()

    def _reload(self) -> None:
        if not self.isVisible():
            return
        unit = self.state.project.crs.unit
        self.distance_label.setText(f"Distance ({unit})")
        self.rise_label.setText(f"Height ({unit})")
        dense = self._dense()
        if self._traced[0] and self._traced[0] != (dense and classes.version(dense)):
            self._drop_cloud()
        if self._heights_for:  # a new cloud makes these stale
            path = self._dense()
            if not path or classes.version(path) != self._heights_for:
                self.state.heights, self._heights_for = None, ""
        self.refresh()

    def _dense(self) -> str:
        path = self.state.project.products.dense
        return path if path and Path(path).exists() else ""

    def _cloud_at_hand(self, path: str):
        """The dense cloud without reading it again: the 3D view's, or its prepared copy."""
        unit = self.state.project.crs.unit
        held = self.state.view_cloud
        if held and held[0] == path:
            model = held[1]
            if model.tiles is not None and model.order is not None:  # every point of it
                return featureline.from_model(model, unit)
        return featureline.kept_cloud(path, unit)

    def _load_heights(self) -> None:
        path = self._dense()
        stamp = classes.version(path) if path else ""
        if stamp != self._heights_for:
            self.state.heights, self._heights_for = None, ""
        if path and self.state.snap and self.state.heights is None:
            unit = self.state.project.crs.unit
            cloud = self._cloud_at_hand(path)
            found = LoadedHeights(cloud, path, unit) if cloud else run_task(
                self, "Reading the dense cloud for elevations",
                lambda p: CloudHeights(path, unit, lambda f: p(f, "")))
            if found is not None:
                self.state.heights, self._heights_for = found, stamp

    def _drop_cloud(self) -> None:
        """Let go of the cloud's files, so they can be written again."""
        self.state.tracer, self._traced = None, ("", None)
        if self._heights_for:  # it may be reading the same file
            self.state.heights, self._heights_for = None, ""

    def _trace_hint(self) -> str:
        if not self._dense():
            return "Trace Edge needs the Dense Point Cloud."
        tracer = self.state.tracer
        if tracer is not None and tracer.confirmed:
            return ("Move along the edge. Click to set a vertex, Enter to end. "
                    "Ctrl+Z takes back the last one.")
        if self.state.trace_multi:
            return ("Click where each line starts, such as bottom, top face, top back and back "
                    "bottom. Then press Enter.")
        return "Click where the line starts, then move along the edge."

    def _trace_lines(self, index: int) -> None:
        state = self.state
        state.trace_multi = index == 1
        if state.tracer is not None:
            state.tracer.finish()
            state.tracer.multi = state.trace_multi
        state.features_changed.emit()
        self.drawn_on.emit()

    def _open_tracer(self) -> None:
        """Read the dense cloud for Trace Edge, unless it has been read already."""
        state, path = self.state, self._dense()
        if not (state.tracing and state.tracer is None and path) or self._opening:
            return
        unit = state.project.crs.unit
        stamp = classes.version(path)
        cloud = self._traced[1] if self._traced[0] == stamp else self._cloud_at_hand(path)
        if cloud is None:
            self._opening = True
            cloud = run_task(self, "Reading the dense cloud to trace on",
                             lambda p: featureline.open_cloud(path, unit, p))
            self._opening = False
            if cloud is None:
                state.set_tool(TOOL_SELECT)
                return
        self._traced = (stamp, cloud)
        state.tracer = featureline.Tracer(cloud, state.trace_multi)
        self.drawn_on.emit()

    def _set_snap(self, on: bool) -> None:
        self.state.snap = on
        self._load_heights()
        self.refresh()

    def _set_snap_lines(self, on: bool) -> None:
        self.state.snap_lines = on
        settings().setValue("linework/snap_lines", on)

    def refresh(self) -> None:
        if not self.isVisible():
            return
        state, project = self.state, self.state.project
        if project.layer(state.active_layer) is None and project.layers:
            state.active_layer = project.layers[0].name
        counts: dict[str, int] = {}
        for f in project.features:
            counts[f.layer] = counts.get(f.layer, 0) + 1
        self.layer.clear()
        for layer in project.layers:
            marks = ("  (breakline)" if layer.breakline else "") \
                + ("  (locked)" if layer.locked else "") + ("" if layer.visible else "  (hidden)")
            self.layer.addItem(swatch(layer.color), layer.name + marks, layer.name)
        self.layer.setCurrentIndex(self.layer.findData(state.active_layer))
        for key, b in self.tools.items():
            b.setChecked(key == state.tool)
        self.hint.setText(HINTS.get(state.tool, ""))
        self.trace_lines.setVisible(state.tracing)
        if state.tracing:
            self.hint.setText(self._trace_hint())
            if state.tracer is None and self._dense():
                QTimer.singleShot(0, self._open_tracer)
        if not state.snap:
            self.snap_note.setText("Elevations come from the surface model.")
        elif not self._dense():
            self.snap_note.setText("No Dense Point Cloud yet, so elevations come from the surface "
                                   "model." if state.dsm() else
                                   "No Dense Point Cloud yet, so points have no elevation.")
        else:
            self.snap_note.setText("")
        self.snap_note.setVisible(bool(self.snap_note.text()))

        chosen = state.selection
        f = project.features[chosen[0]] if len(chosen) == 1 else None
        vertex = state.vertex if f is not None and state.vertex is not None \
            and state.vertex < len(f.vertices) else None
        for name, on in self._can().items():
            getattr(self, name).setEnabled(on)
        # Elevations are read only once something is about to need them.
        if state.snap and state.heights is None and (state.drawing or chosen) and self._dense():
            QTimer.singleShot(0, self._load_heights)

        self.point_box.setVisible(vertex is not None)
        if vertex is not None:
            e, n, z = f.vertices[vertex]
            d = project.crs.decimals
            self.point_title.setText(f"<b>Point {vertex + 1}</b>")
            self.northing.setText(f"{n:,.{d}f}")
            self.easting.setText(f"{e:,.{d}f}")
            self.elevation.setText("" if z is None else f"{z:.{d}f}")
            self.source.setText("–" if z is None else
                                geometry.SOURCES.get(geometry.source_of(f, vertex), "Not recorded"))

        self.lines.blockSignals(True)
        self.lines.clear()
        numbers: dict[str, int] = {}
        for i, feature in enumerate(project.features):
            numbers[feature.layer] = numbers.get(feature.layer, 0) + 1
            layer = project.layer(feature.layer)
            size = ("spot" if feature.kind == KIND_POINT else
                    f"{geometry.length(feature, geometry.TOLERANCE[project.crs.unit] * 3):,.1f} "
                    f"{project.crs.unit}")
            item = QListWidgetItem(swatch(layer.color if layer else "#888888"),
                                   f"{feature.layer} {numbers[feature.layer]}    {size}")
            item.setToolTip(f"Elevations: {geometry.source_summary(feature)}")
            self.lines.addItem(item)
        if chosen:
            self.lines.setCurrentRow(state.selected)
            self.lines.clearSelection()
            for i in chosen:
                self.lines.item(i).setSelected(True)
        self.lines.blockSignals(False)

    # Actions ---------------------------------------------------------------

    def _tool(self, key: str) -> None:
        self.state.set_tool(key)
        self.refresh()
        self.drawn_on.emit()

    def _can(self) -> dict[str, bool]:
        """Which edits the selection allows, by button name."""
        state, features = self.state, self.state.project.features
        chosen = [features[i] for i in state.selection]
        f = chosen[0] if len(chosen) == 1 else None
        vertex = f is not None and state.vertex is not None and state.vertex < len(f.vertices)
        lines = [g for g in chosen if g.kind != KIND_POINT]
        line = f is not None and f.kind != KIND_POINT
        return {
            "join": any(g.kind == KIND_LINE for g in lines),
            "break_": vertex,
            "close_": any(g.kind == KIND_LINE and len(g.vertices) > 2 for g in lines),
            "add_point": line and vertex,
            "delete": bool(chosen),
            "to_curve": bool(lines),
            "to_arc": line and vertex,
            "to_line": bool(lines),
            "offset": line,
            "undo": bool(state._undo or state.draft
                         or state.tracer is not None and state.tracer.active),
            "redo": bool(state._redo),
        }

    def _pick_lines(self) -> None:
        rows = sorted(self.lines.row(item) for item in self.lines.selectedItems())
        if rows:
            self.state.set_tool(TOOL_SELECT)
        current = self.lines.currentRow()
        self.state.select_many(rows, current if current in rows else None)

    def _chosen_lines(self) -> list:
        """The selected lines that may be changed, spot elevations left out."""
        features = self.state.project.features
        return [features[i] for i in self.state.editable() if features[i].kind != KIND_POINT]

    def _replace(self, *features) -> None:
        """Put these in the selected line's place."""
        def change():
            i = self.state.selected
            self.state.project.features[i:i + 1] = list(features)
            self.state.vertex = None
        self.state.edit(change)

    def _delete(self) -> None:
        if len(self.state.selection) != 1:
            self.state.delete_selected()
            return
        f = self.state.current()
        if f is None:
            return
        k = self.state.vertex
        if k is None or f.kind == KIND_POINT:
            self.state.delete_selected()
            return

        def change():
            if geometry.delete_point(f, k):
                self.state.vertex = None
            else:
                del self.state.project.features[self.state.selected]
                self.state.selected = self.state.vertex = None
        self.state.edit(change)

    def _break(self) -> None:
        f = self.state.current()
        if f is not None and self.state.vertex is not None:
            parts = geometry.break_at(f, self.state.vertex)
            if parts == [f]:
                self.state.message.emit("Pick a point that isn't an end of the line.")
            else:
                self._replace(*parts)

    def _close(self) -> None:
        chosen = [f for f in self._chosen_lines() if f.kind == KIND_LINE and len(f.vertices) > 2]
        if chosen:
            def change():
                for f in chosen:
                    f.kind = KIND_POLYGON
            self.state.edit(change)

    def _join(self) -> None:
        """One selected line takes in any line ending near it; several join each other."""
        state, features = self.state, self.state.project.features
        reach = geometry.JOIN[state.project.crs.unit]

        def usable(i):
            layer = state.project.layer(features[i].layer)
            return not (layer and (layer.locked or not layer.visible))

        several = len(state.selection) > 1
        pool = [features[i] for i in (state.editable() if several else range(len(features)))
                if usable(i)]
        first = state.current() if not several else None
        if not several and first is None:
            return
        work = list(features)
        kept: list = []
        changed = False
        for start in ([first] if first else pool):
            if not any(x is start for x in work) or any(x is start for x in kept):
                continue
            line = start
            while True:
                for other in pool:
                    if other is line or other is start or not any(x is other for x in work):
                        continue
                    joined = geometry.join(line, other, reach)
                    if joined:
                        work = [joined if x is line else x for x in work if x is not other]
                        line, changed = joined, True
                        break
                else:
                    break
                if not several:
                    break
            kept.append(line)
        if not changed:
            state.message.emit("No other line ends close enough to join.")
            return

        def change():
            features[:] = work
            state.selected, state.vertex = None, None
            found = [i for i, x in enumerate(features) if any(x is k for k in kept)]
            state.select_many(found)
        state.edit(change)

    def _spot(self, spot: list, z: float | None, ok: bool) -> tuple[list, str]:
        """A new point part way along a line, and where its elevation came from."""
        z, source = (z, self.state.height_source()) if ok else (spot[2], "between")
        self.state.warn_step(spot[0], spot[1], source)
        return [spot[0], spot[1], z], source if z is not None else ""

    def _add_point(self) -> None:
        f = self.state.current()
        k = self.state.vertex
        if f is None or k is None:
            return
        if k >= geometry.piece_count(f):
            k -= 1
        spot = geometry.midpoint(f, k, geometry.TOLERANCE[self.state.project.crs.unit])
        z, ok = self.state.height_at(spot[0], spot[1])

        def change():
            self.state.vertex = geometry.add_point(f, k, *self._spot(spot, z, ok))
        self.state.edit(change)

    def _set_piece(self, k: int, kind) -> None:
        f = self.state.current()
        if f is None:
            return

        def change():
            pieces = geometry.pieces(f)
            pieces[k] = kind
            f.segments = pieces if any(p is not None for p in pieces) else []
        self.state.edit(change)

    def _arc_piece(self, k: int) -> None:
        f = self.state.current()
        if f is not None:
            self._set_piece(k, geometry.midpoint(f, k, geometry.TOLERANCE[
                self.state.project.crs.unit]))
            self.state.message.emit("Now drag the square handle onto the curve.")

    def _to_arc(self) -> None:
        f = self.state.current()
        if f is not None and self.state.vertex is not None:
            self._arc_piece(min(self.state.vertex, geometry.piece_count(f) - 1))

    def _shape(self, kind) -> None:
        if len(self.state.selection) == 1 and kind is None and self.state.vertex is not None:
            f = self.state.current()
            if f is not None:
                self._set_piece(min(self.state.vertex, geometry.piece_count(f) - 1), None)
            return
        chosen = self._chosen_lines()
        if chosen:
            def change():
                for f in chosen:
                    f.segments = [kind] * geometry.piece_count(f) if kind else []
            self.state.edit(change)

    def _list_menu(self, at) -> None:
        item = self.lines.itemAt(at)
        row = self.lines.row(item) if item else None
        if row is not None and row not in self.state.selection:
            self.state.set_tool(TOOL_SELECT)
            self.state.select(row)
        if row is None and len(self.state.selection) < 2:
            return
        self.selection_menu(row, self.lines.viewport().mapToGlobal(at))

    def selection_menu(self, clicked: int | None, at) -> None:
        """The Edit buttons and the layer choices for the selected lines."""
        menu = self.build_menu(clicked)
        if menu is not None:
            menu.exec(at)

    def build_menu(self, clicked: int | None) -> QMenu | None:
        state, project = self.state, self.state.project
        chosen = state.selection
        if not chosen:
            return None
        clicked = state.selected if clicked is None else clicked
        menu = QMenu(self)
        title = state.name_of(chosen[0]) if len(chosen) == 1 else f"{len(chosen)} Lines Selected"
        menu.addAction(title).setEnabled(False)
        menu.addSeparator()
        can = self._can()
        for name, text, slot in (
                ("join", "Join", self._join), ("break_", "Break", self._break),
                ("close_", "Close", self._close), ("add_point", "Add Point", self._add_point),
                ("to_curve", "Fit Curve", lambda: self._shape("curve")),
                ("to_arc", "To Arc", self._to_arc),
                ("to_line", "Straighten", lambda: self._shape(None)), (None, "", None),
                ("undo", "Undo", state.undo), ("redo", "Redo", state.redo)):
            if name is None:
                menu.addSeparator()
            else:
                menu.addAction(text, slot).setEnabled(can[name])
        _danger_action(menu, "Delete", self._delete, can["delete"])
        menu.addSeparator()
        layers = [project.layer(n) for n in dict.fromkeys(project.features[i].layer for i in chosen)]
        layers = [x for x in layers if x]
        own = project.layer(project.features[clicked].layer)
        several = len(layers) > 1
        name = "Layers" if several else own.name if own else "Layer"
        movable = bool(state.editable())
        menu.addAction("Move to New Layer…", self._move_to_new_layer).setEnabled(movable)
        move = menu.addMenu("Move to Layer")
        move.setEnabled(movable)
        for layer in project.layers:
            move.addAction(swatch(layer.color), layer.name,
                           lambda n=layer.name: self._move_to_layer(n)).setEnabled(not layer.locked)
        if own:
            menu.addAction(f"{name} Color…", lambda: self._color(layers))
            visible = any(x.visible for x in layers)
            menu.addAction(f"{'Hide' if visible else 'Show'} {name}",
                           lambda: self._set_layers(layers, "visible", not visible))
            locked = all(x.locked for x in layers)
            menu.addAction(f"{'Unlock' if locked else 'Lock'} {name}",
                           lambda: self._set_layers(layers, "locked", not locked))
            menu.addSeparator()
            menu.addAction(f"Delete Layer {'' if several else own.name}".strip() + "…",
                           lambda: self._delete_layer(own)).setEnabled(not several)
        return menu

    def view_menu(self, what: str, k: int, at) -> None:
        """A right-click in one of the views."""
        if what == "lines":
            self.selection_menu(k, at)
            return
        f = self.state.current()
        if f is None:
            return
        menu = QMenu(self)
        if what == "point":
            self.state.select(self.state.selected, k)
            menu.addAction("Delete Point", self._delete)
            menu.addAction("Break Here", self._break)
        else:
            if isinstance(geometry.pieces(f)[k], list):
                menu.addAction("Convert to Line", lambda: self._set_piece(k, None))
            else:
                menu.addAction("Convert to Arc", lambda: self._arc_piece(k))
                menu.addAction("Make Curved", lambda: self._set_piece(k, "curve"))
                menu.addAction("Make Straight", lambda: self._set_piece(k, None))

            def add():
                spot = geometry.midpoint(f, k, geometry.TOLERANCE[self.state.project.crs.unit])
                z, ok = self.state.height_at(spot[0], spot[1])

                def change():
                    self.state.vertex = geometry.add_point(f, k, *self._spot(spot, z, ok))
                self.state.edit(change)
            menu.addAction("Add Point", add)
        menu.exec(at)

    def _type_elevation(self) -> None:
        f, k = self.state.current(), self.state.vertex
        if f is None or k is None or k >= len(f.vertices) or not self.elevation.isModified():
            return
        self.elevation.setModified(False)
        try:
            z = float(self.elevation.text().replace(",", ""))
        except ValueError:
            self.refresh()
            return

        def change():
            geometry.set_vertex(f, k, [f.vertices[k][0], f.vertices[k][1], z], geometry.TYPED)
        self.state.edit(change)

    def _offset(self) -> None:
        f = self.state.current()
        if f is None:
            return
        try:
            distance, rise = float(self.distance.text()), float(self.rise.text())
            moved = geometry.offset(f, abs(distance), rise, self.side.currentText() == "Left",
                                    geometry.TOLERANCE[self.state.project.crs.unit])
        except ValueError as exc:
            self.state.message.emit(str(exc) if "Offset" in str(exc) or "radius" in str(exc)
                                    else "Type the distance and height as numbers.")
            return

        def change():
            self.state.project.features.append(moved)
        self.state.edit(change)

    # Layers ----------------------------------------------------------------

    def _pick_layer(self, index: int) -> None:
        self.state.active_layer = self.layer.itemData(index)
        self.refresh()

    def _layer_menu(self, under: QWidget) -> None:
        layer = self.state.project.layer(self.state.active_layer)
        menu = QMenu(self)
        menu.addAction("New Layer…", self._new_layer)
        if layer:
            menu.addAction("Color…", lambda: self._color([layer]))
            menu.addAction("Show" if not layer.visible else "Hide",
                           lambda: self._flip(layer, "visible"))
            menu.addAction("Unlock" if layer.locked else "Lock", lambda: self._flip(layer, "locked"))
            menu.addAction("Stop Using as Breakline" if layer.breakline else "Use as Breakline",
                           lambda: self._flip(layer, "breakline"))
            move = menu.addAction(f"Move Selected to {layer.name}",
                                  lambda: self._move_to_layer(layer.name))
            move.setEnabled(bool(self.state.editable()) and not layer.locked)
            menu.addSeparator()
            menu.addAction("Delete Layer", lambda: self._delete_layer(layer))
        menu.exec(under.mapToGlobal(under.rect().bottomLeft()))

    def _layers_changed(self) -> None:
        self.state.touch(self.state.features_changed)

    def _ask_layer(self) -> tuple[str, bool, bool]:
        """(name, breakline, accepted) from the New Layer box."""
        box = QDialog(self)
        box.setWindowTitle("New Layer")
        column = QVBoxLayout(box)
        column.addWidget(QLabel("Layer Name"))
        name = QLineEdit()
        name.setMinimumWidth(240)
        column.addWidget(name)
        row = QHBoxLayout()
        row.addWidget(QLabel("Breakline"), 1)
        breakline = OnOff()
        breakline.setToolTip("Lines on this layer shape the surface made by Export Surface, "
                             "and go into\nits LandXML file as breaklines.")
        row.addWidget(breakline)
        column.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(box.accept)
        buttons.rejected.connect(box.reject)
        column.addWidget(buttons)
        name.setFocus()
        ok = box.exec() == QDialog.DialogCode.Accepted
        box.deleteLater()
        return name.text(), breakline.isChecked(), ok

    def _new_layer_name(self) -> tuple[str, bool]:
        """Ask for a layer; the name is empty if cancelled or unusable."""
        name, breakline, ok = self._ask_layer()
        name = name.strip()
        if not ok or not name:
            return "", False
        # Characters AutoCAD rejects in layer names.
        if any(c in '<>/\\":;?*|=,`' for c in name):
            QMessageBox.warning(self, "New Layer", "That name has characters AutoCAD doesn't allow.")
        elif any(x.name.lower() == name.lower() for x in self.state.project.layers):
            QMessageBox.warning(self, "New Layer", "A layer with that name already exists.")
        else:
            return name, breakline
        return "", False

    def _new_layer(self) -> None:
        name, breakline = self._new_layer_name()
        if name:
            self.state.project.layers.append(Layer(name, "#ffffff", breakline=breakline))
            self.state.active_layer = name
            self._layers_changed()

    def _move_to_new_layer(self) -> None:
        name, breakline = self._new_layer_name()
        if not name:
            return
        color = QColorDialog.getColor(QColor("#ffffff"), self, "Layer Color")
        if not color.isValid():
            return
        self.state.project.layers.append(Layer(name, color.name(), breakline=breakline))
        self.state.active_layer = name
        self._move_to_layer(name)

    def _color(self, layers: list) -> None:
        color = QColorDialog.getColor(QColor(layers[0].color), self, "Layer Color")
        if color.isValid():
            for layer in layers:
                layer.color = color.name()
            self._layers_changed()

    def _flip(self, layer: Layer, what: str) -> None:
        self._set_layers([layer], what, not getattr(layer, what))

    def _set_layers(self, layers: list, what: str, value: bool) -> None:
        for layer in layers:
            setattr(layer, what, value)
        self.state.selected = self.state.vertex = None
        self._layers_changed()

    def _move_to_layer(self, name: str) -> None:
        features = self.state.project.features
        chosen = [features[i] for i in self.state.editable()]
        if chosen:
            def change():
                for f in chosen:
                    f.layer = name
            self.state.edit(change)
            self.state.features_changed.emit()

    def _delete_layer(self, layer: Layer) -> None:
        project = self.state.project
        count = sum(f.layer == layer.name for f in project.features)
        if count and QMessageBox.question(
                self, "Delete Layer", f"Delete {layer.name} and the {count} lines on it?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self.state.forget()  # Undo keeps lines only, so it can't bring a layer back
        project.layers.remove(layer)
        project.features = [f for f in project.features if f.layer != layer.name]
        self.state.selected = self.state.vertex = None
        self.state.active_layer = project.layers[0].name if project.layers else ""
        self._layers_changed()

    def export(self) -> None:
        if not self.state.project.features:
            QMessageBox.information(self, "Export", "There is no linework to export yet.")
            return
        ExportDialog(self.state, self).exec()


class LineworkDock(QObject):
    """A page's place for the panel: its button, the space beside the view and the keys."""

    def __init__(self, panel: LineworkPanel, page: QWidget, row: QHBoxLayout,
                 slot: QHBoxLayout, view: QWidget, other: QAbstractButton | None = None):
        super().__init__(page)
        self.panel, self.state = panel, panel.state
        self.page, self.row, self.other = page, row, other
        self.button = chip("Linework")
        self.button.setAutoExclusive(False)
        self.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.button.setToolTip("Shows or hides the Linework panel. Hidden, nothing can be drawn "
                               "or changed.")
        self.button.clicked.connect(self._pressed)
        slot.addWidget(self.button)
        panel.drawn_on.connect(lambda: page.isVisible() and view.setFocus())
        if other is not None:  # it shares the right side, so only one at a time
            other.toggled.connect(lambda _: self.apply())
        panel.shown_changed.connect(self.apply)

        state = self.state
        self.keys = []
        for keys, run in ((QKeySequence.StandardKey.Undo, state.undo),
                          (QKeySequence("Ctrl+Y"), state.redo),
                          (QKeySequence.StandardKey.Delete, panel._delete),
                          (QKeySequence(Qt.Key.Key_Escape), state.cancel),
                          (QKeySequence(Qt.Key.Key_F3), panel.snap_to_lines.click)):
            shortcut = QShortcut(QKeySequence(keys), page, run)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.keys.append(shortcut)
        # Space is taken before whatever has the focus, so it can't press a button.
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, obj, event):
        if (event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Space
                and (self.state.drawing or self.state.tracing)
                and self.page.isVisible() and self.active
                and isinstance(obj, QWidget) and obj.window() is self.page.window()
                and not isinstance(obj, QLineEdit)):
            self.state.finish()
            return True
        return False

    @property
    def active(self) -> bool:
        if getattr(self.page, "card_open", False):  # a control point's window is there
            return False
        return self.panel.shown and not (self.other is not None and self.other.isChecked()
                                         and self.other.isEnabled())

    def _pressed(self, on: bool) -> None:
        if on and getattr(self.page, "card_open", False) and not self.page.close_card():
            self.button.setChecked(False)
            return
        if on and self.other is not None:
            self.other.setChecked(False)
        self.panel.set_shown(on)

    def apply(self) -> None:
        active = self.active
        self.button.setChecked(active)
        for shortcut in self.keys:
            shortcut.setEnabled(active)
        if not self.page.isVisible():
            return
        if active:
            if self.panel.parentWidget() is not self.page:
                self.row.addWidget(self.panel)
            self.panel.show()
            if self.state.tool == TOOL_PAN:
                self.state.set_tool(TOOL_SELECT)
            self.panel._reload()
        else:
            if self.panel.parentWidget() is self.page:
                self.panel.hide()
            self.state.set_tool(TOOL_PAN)


class ExportDialog(QDialog):
    """Which layers to write, which keep their elevations, and the file type."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.setWindowTitle("Export to Civil 3D")
        self.setMinimumWidth(520)
        column = QVBoxLayout(self)
        column.setContentsMargins(20, 16, 20, 16)
        column.setSpacing(10)
        grid = QGridLayout()
        grid.setHorizontalSpacing(22)
        grid.setVerticalSpacing(10)
        for i, title in enumerate(("Layer", "Export", "Elevations")):
            grid.addWidget(muted(title), 0, i)
        grid.setColumnStretch(0, 1)
        self.rows = []
        project = state.project
        used = [x for x in project.layers if any(f.layer == x.name for f in project.features)]
        for i, layer in enumerate(used, 1):
            count = sum(f.layer == layer.name for f in project.features)
            name = QLabel(f"{layer.name}    ({count} line{'s' if count > 1 else ''})"
                          + ("" if layer.visible else "  hidden"))
            include = QCheckBox()
            include.setChecked(layer.export and layer.visible)
            include.setEnabled(layer.visible)
            solid = OnOff()
            solid.setChecked(layer.elevations)
            solid.setEnabled(include.isChecked())
            include.toggled.connect(solid.setEnabled)
            grid.addWidget(name, i, 0)
            grid.addWidget(include, i, 1, Qt.AlignmentFlag.AlignHCenter)
            grid.addWidget(solid, i, 2, Qt.AlignmentFlag.AlignHCenter)
            self.rows.append((layer, include, solid))
        column.addLayout(grid)
        column.addWidget(rule())
        unit = project.crs.unit
        column.addWidget(muted(
            "Layers with elevations on export as 3D lines, with arcs and curves as short straight "
            f"pieces within {geometry.TOLERANCE[unit]:g} {unit} of the curve. Layers with "
            "elevations off export flat at 0, with true arcs in DXF."))
        row = QHBoxLayout()
        row.addWidget(muted("File Type"), 1)
        self.kind = ChipRow((("DXF", "dxf"), ("Shapefile", "shp")))
        row.addWidget(self.kind)
        column.addLayout(row)
        column.addWidget(muted(f"Coordinates: {project.crs.name}, {unit}"))
        column.addLayout(_row(button("Cancel", self.reject),
                              button("Export", self._write, primary=True)))

    def _write(self) -> None:
        state = self.state
        for layer, include, solid in self.rows:
            if layer.visible:
                layer.export = include.isChecked()
            layer.elevations = solid.isChecked()
        state.set_modified()
        suffix = self.kind.currentData()
        start = str((state.path.parent if state.path else Path.home())
                    / f"{state.project.name} linework.{suffix}")
        path, _ = QFileDialog.getSaveFileName(self, "Export", start,
                                              f"{self.kind.currentText()} (*.{suffix})")
        if not path:
            return
        write = dxf.export_dxf if suffix == "dxf" else dxf.export_shapefile
        try:
            counts = write(state.project, path)
        except (OSError, RuntimeError) as exc:
            QMessageBox.critical(self, "Export", str(exc))
            return
        note = f"Exported {counts['3d']} with elevations"
        if counts["2d"]:
            note += f" and {counts['2d']} flat"
        state.message.emit(f"{note} to {path}")
        self.accept()
