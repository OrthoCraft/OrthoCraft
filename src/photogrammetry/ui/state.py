"""The open project and the drawing state, shared by every view."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from photogrammetry.core.log import Log
from photogrammetry.core.project import (KIND_LINE, KIND_POINT, KIND_POLYGON, Feature, Project)
from photogrammetry.core.raster import Raster

TOOL_PAN = "pan"
TOOL_SELECT = "select"
TOOL_CURVE = "curve"  # a line whose pieces follow a smooth curve
TOOL_ARC = "arc"  # a line piece through three clicks
TOOL_TRACE = "trace"  # a line that follows a curb or wall from three clicks
LINE_TOOLS = (KIND_LINE, TOOL_CURVE, TOOL_ARC)  # may be mixed within one line
MIN_VERTICES = {KIND_LINE: 2, TOOL_CURVE: 2, TOOL_ARC: 2, KIND_POLYGON: 3, KIND_POINT: 1}
UNDO_LIMIT = 100


class AppState(QObject):
    project_replaced = Signal()
    photos_changed = Signal()
    points_changed = Signal()
    crs_changed = Signal()
    products_changed = Signal()
    release_files = Signal()  # about to be rewritten; let go of them
    log_added = Signal()
    features_changed = Signal()  # includes layers, draft and selection
    modified_changed = Signal()
    message = Signal(str)
    line_finished = Signal(int)  # its number in the project's lines

    def __init__(self):
        super().__init__()
        self.project = Project()
        self.path: Path | None = None
        self.log = Log()
        self.modified = False
        self.processing = False  # something is running in the background
        self.tool = TOOL_PAN
        self.active_layer = self.project.layers[0].name
        self.draft: list[list[float | None]] = []
        self._selected: int | None = None
        self._also: set[int] = set()  # other lines selected along with it
        self.snap_lines = True
        self.vertex: int | None = None  # the picked point of the selected line
        self.draft_segments: list = []
        self.draft_sources: list[str] = []  # where the elevation of each drawn point came from
        self.pending_mid: list | None = None  # an arc's middle click, waiting for its end
        self.snap = True  # take elevations from the dense cloud
        self.trace_multi = False  # several lines side by side, not one
        self.tracer = None  # core.featureline.Tracer, while the Trace Edge tool has its cloud
        self.detail = 60  # level of detail in the 3D views, 0 to 100
        self.heights = None  # core.heights.CloudHeights of the dense cloud, once loaded
        self.view_cloud = None  # (path, core.model3d.Model) the 3D view holds
        self._undo: list = []
        self._redo: list = []
        self._dsm: Raster | None = None
        self.rewriting = False  # the products are being remade: don't open them
        self.release_files.connect(self._close_dsm)

    def _close_dsm(self) -> None:
        self._dsm = None

    # Selection -----------------------------------------------------------

    @property
    def selected(self) -> int | None:
        """The line being worked on. Setting it drops any others selected with it."""
        return self._selected

    @selected.setter
    def selected(self, index: int | None) -> None:
        self._selected, self._also = index, set()

    @property
    def selection(self) -> list[int]:
        if self._selected is None:
            return []
        return sorted(i for i in {self._selected, *self._also} if i < len(self.project.features))

    def select_many(self, indices, primary: int | None = None) -> None:
        indices = list(indices)
        if primary not in indices:
            primary = indices[-1] if indices else None
        if len(indices) != 1:
            self.vertex = None
        elif primary != self._selected:
            self.vertex = None
        self._selected, self._also = primary, set(indices) - {primary}
        self.features_changed.emit()

    def toggle(self, index: int) -> None:
        """Add a line to the selection, or take it out."""
        chosen = set(self.selection) ^ {index}
        self.select_many(sorted(chosen), index if index in chosen else None)

    def editable(self) -> list[int]:
        """The selected lines whose layers aren't locked."""
        out = []
        for i in self.selection:
            layer = self.project.layer(self.project.features[i].layer)
            if not (layer and layer.locked):
                out.append(i)
        return out

    def name_of(self, index: int) -> str:
        layer = self.project.features[index].layer
        number = sum(f.layer == layer for f in self.project.features[:index + 1])
        return f"{layer} {number}"

    def set_project(self, project: Project, path: Path | None) -> None:
        self.project, self.path = project, path
        self.draft, self.selected, self._dsm = [], None, None
        self.tracer = None
        self.draft_segments, self.pending_mid, self.vertex = [], None, None
        self.draft_sources = []
        self.heights, self._undo, self._redo = None, [], []
        self.log = Log(path)
        self.log.close_unfinished()
        if not project.layer(self.active_layer) and project.layers:
            self.active_layer = project.layers[0].name
        self.project_replaced.emit()
        self.set_modified(False)

    def add_log(self, kind: str, message: str, opens: str = "", closes: str = "") -> None:
        if self.path:
            self.log.move(self.path)  # after Save As
        self.log.add(kind, message, opens, closes)
        self.log_added.emit()

    def set_modified(self, value: bool = True) -> None:
        self.modified = value
        self.modified_changed.emit()

    def touch(self, signal) -> None:
        """Record an edit and tell the views that care."""
        signal.emit()
        self.set_modified()

    # Elevation -----------------------------------------------------------

    def dsm(self) -> Raster | None:
        path = self.project.products.dsm
        if self.rewriting or not path or not Path(path).exists():
            return None
        if self._dsm is None or self._dsm.path != path:
            self._dsm = Raster(path)
        return self._dsm

    def elevation(self, e: float, n: float) -> float | None:
        dsm = self.dsm()
        return None if dsm is None else dsm.sample(e, n)

    def height_at(self, e: float, n: float) -> tuple[float | None, bool]:
        """(elevation, whether a point may go here) for a place picked in plan."""
        if self.snap and self.heights is not None:
            z = self.heights.sample(e, n)
            return z, z is not None
        return self.elevation(e, n), True

    def warn_step(self, e: float, n: float, source: str) -> None:
        """Say so when a height read from the cloud could be the top or the bottom of a step."""
        found = self.heights.step(e, n) if source == "cloud" and self.heights is not None else None
        if found is not None:
            unit = self.project.crs.unit
            self.message.emit(f"\u26a0 Cloud heights within {self.heights.reach:.1f} {unit} of this "
                              f"point differ by {found:.2f} {unit}. Check whether it should be the "
                              "top or the bottom.")

    def height_source(self) -> str:
        """Where height_at gets its elevations: a key of core.linework.SOURCES."""
        return "cloud" if self.snap and self.heights is not None else "surface"

    # Drawing -------------------------------------------------------------

    @property
    def drawing(self) -> bool:
        return self.tool in MIN_VERTICES

    def set_tool(self, tool: str) -> None:
        if tool != self.tool:
            if not (tool in LINE_TOOLS and self.tool in LINE_TOOLS):
                self._drop_draft()
            self.tracer = None
            self.pending_mid = None
            self.tool = tool
            if tool != TOOL_SELECT:
                self.selected = self.vertex = None
            self.features_changed.emit()

    def _drop_draft(self) -> None:
        self.draft, self.draft_segments, self.pending_mid = [], [], None
        self.draft_sources = []

    def add_vertex(self, e: float, n: float, z: float | None, source: str = "") -> None:
        if not self.drawing:
            return
        layer = self.project.layer(self.active_layer)
        if layer is None:
            self.message.emit("Add a layer before drawing.")
            return
        if layer.locked:
            self.message.emit(f"{layer.name} is locked.")
            return
        layer.visible = True
        if self.tool == TOOL_ARC and self.draft and self.pending_mid is None:
            self.pending_mid = [e, n, z]
            self.message.emit("Now click the end of the arc.")
            self.warn_step(e, n, source)
            self.features_changed.emit()
            return
        if self.draft:
            self.draft_segments.append(self.pending_mid if self.tool == TOOL_ARC else
                                       "curve" if self.tool == TOOL_CURVE else None)
        self.pending_mid = None
        self.draft.append([e, n, z])
        self.draft_sources.append(source if z is not None else "")
        self.warn_step(e, n, source)
        if self.tool == KIND_POINT:
            self.finish()
        else:
            self.features_changed.emit()

    # Following an edge ---------------------------------------------------

    @property
    def tracing(self) -> bool:
        return self.tool == TOOL_TRACE

    def _traced(self) -> bool:
        """Whether an edge is being followed right now."""
        return self.tracing and self.tracer is not None and self.tracer.active

    def trace_click(self, e: float, n: float, z: float | None = None) -> None:
        if self.tracer is None:
            self.message.emit("Trace Edge needs the Dense Point Cloud.")
            return
        layer = self.project.layer(self.active_layer)
        if layer is None or layer.locked:
            self.message.emit("Add a layer before drawing." if layer is None
                              else f"{layer.name} is locked.")
            return
        if not self.tracer.click(e, n, z):
            self.message.emit("No measured points there. Zoom in, or pick another spot.")
        self.features_changed.emit()

    def trace_move(self, e: float, n: float) -> bool:
        """Draw as far as the cursor; True when the view needs painting again."""
        return self._traced() and self.tracer.move(e, n)

    def _keep_traced(self, lines: list | None) -> None:
        layer = self.project.layer(self.active_layer)
        if not lines or layer is None:
            self.features_changed.emit()
            return
        layer.visible = True
        features = [Feature(self.active_layer, KIND_LINE, vertices, segments,
                            sources=["edge"] * len(vertices)) for vertices, segments in lines]

        def add():
            self.project.features.extend(features)
            self.selected, self.vertex = len(self.project.features) - 1, None
        self.edit(add)
        self.line_finished.emit(len(self.project.features) - 1)

    def draft_feature(self, extra: list | None = None) -> Feature:
        kind = self.tool if self.tool in (KIND_POINT, KIND_POLYGON) else KIND_LINE
        return Feature(self.active_layer, kind, self.draft + ([extra] if extra else []),
                       list(self.draft_segments),
                       sources=self.draft_sources + ([""] if extra else [])
                       if any(self.draft_sources) else [])

    def close_draft(self) -> None:
        """Finish the line being drawn back at its start."""
        if len(self.draft) < 3:
            self.finish()
            return
        closing = (self.pending_mid if self.tool == TOOL_ARC else
                   "curve" if self.tool == TOOL_CURVE else None)
        self.finish(closing=(closing,))

    def finish(self, closing: tuple | None = None) -> None:
        if self._traced():  # Enter closes the starts first, then ends the lines
            self._keep_traced(self.tracer.enter())
            return
        if not self.drawing or not self.draft:
            return
        if len(self.draft) < MIN_VERTICES[self.tool]:
            self.message.emit(f"A line needs at least {MIN_VERTICES[self.tool]} points.")
            return
        feature = self.draft_feature()
        if closing is not None:
            feature.kind = KIND_POLYGON
            feature.segments = feature.segments + list(closing)
        if not any(k is not None for k in feature.segments):
            feature.segments = []
        self._drop_draft()

        def add():
            self.project.features.append(feature)
            self.selected, self.vertex = len(self.project.features) - 1, None
        self.edit(add)
        self.line_finished.emit(len(self.project.features) - 1)

    def undo_vertex(self) -> None:
        if self._traced():
            self.tracer.undo()
            self.features_changed.emit()
            return
        if self.pending_mid is not None:
            self.pending_mid = None
        elif self.draft:
            self.draft.pop()
            self.draft_sources.pop()
            if self.draft_segments:
                self.draft_segments.pop()
        self.features_changed.emit()

    def cancel(self) -> None:
        """Drop the line being drawn; with none, clear the selection."""
        if self._traced():  # what has been set is kept
            self._keep_traced(self.tracer.finish())
            return
        if self.draft or self.pending_mid is not None:
            self._drop_draft()
        else:
            self.selected = self.vertex = None
        self.features_changed.emit()

    # Editing -------------------------------------------------------------

    def current(self) -> Feature | None:
        """The selected line, if there is one and its layer may be changed."""
        if self.selected is None or self.selected >= len(self.project.features):
            return None
        f = self.project.features[self.selected]
        layer = self.project.layer(f.layer)
        if layer and layer.locked:
            self.message.emit(f"{layer.name} is locked.")
            return None
        return f

    def remember(self) -> None:
        """Keep the lines as they are now, for Undo."""
        self._undo = (self._undo + [copy.deepcopy(self.project.features)])[-UNDO_LIMIT:]
        self._redo = []

    def forget(self) -> None:
        self._undo, self._redo = [], []

    def edit(self, change) -> None:
        self.remember()
        change()
        self.touch(self.features_changed)

    def _restore(self, source: list, keep: list) -> None:
        if source:
            keep.append(copy.deepcopy(self.project.features))
            self.project.features = source.pop()
            self.selected = self.vertex = None
            self.touch(self.features_changed)

    def undo(self) -> None:
        if self._traced():
            self.undo_vertex()
            return
        if self.draft or self.pending_mid is not None:
            self.undo_vertex()
        else:
            self._restore(self._undo, self._redo)

    def redo(self) -> None:
        self._restore(self._redo, self._undo)

    def select(self, index: int | None, vertex: int | None = None) -> None:
        self.selected, self.vertex = index, vertex
        self.features_changed.emit()

    def delete_selected(self) -> None:
        chosen = self.editable()
        if not chosen:
            self.current()  # says why
            return

        def drop():
            for i in reversed(chosen):
                del self.project.features[i]
            self.selected = self.vertex = None
        self.edit(drop)
