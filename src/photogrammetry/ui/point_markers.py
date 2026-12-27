"""Control and check points in a 3D view, with the cameras and the lines to them."""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk

from photogrammetry.core.project import ROLE_CHECK, ROLE_CONTROL

from . import theme

CAMERA, LINE, BRIGHT = "#5aa9ff", "#ff9a3c", "#ffe14d"
TRIANGLE = ((0, 10), (-9, -6), (9, -6))  # the cap of a control point's pin
SQUARE = ((-7, -7), (7, -7), (7, 7), (-7, 7))  # of a check point's and one that is off
CONE = ((0, 0), (7, 19), (-7, 19))  # its tip is on the ground point
GROUND = tuple((11 * np.cos(a), 5 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 25)[:-1])
EXAGGERATE = 50  # times a computed pin is moved from the surveyed one, when asked for
RING = tuple((17 * np.cos(a), 17 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 33)[:-1])
_PYRAMID = np.array([[0, 0, 0], [-.7, -.5, 1], [.7, -.5, 1], [.7, .5, 1], [-.7, .5, 1]])
_EDGES = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))


def _flat(outline, colour, fill=True, width=3.0) -> vtk.vtkActor2D:
    """A shape of fixed size on screen, pinned to a place in the scene."""
    points, cells = vtk.vtkPoints(), vtk.vtkCellArray()
    for x, y in outline:
        points.InsertNextPoint(float(x), float(y), 0)
    ids = list(range(len(outline)))
    if not fill:
        ids.append(0)
    cells.InsertNextCell(len(ids), ids)
    data = vtk.vtkPolyData()
    data.SetPoints(points)
    (data.SetPolys if fill else data.SetLines)(cells)
    mapper = vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(data)
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*pv.Color(colour).float_rgb)
    actor.GetProperty().SetLineWidth(width)
    actor.GetPositionCoordinate().SetCoordinateSystemToWorld()
    return actor


def _label(text: str, at) -> vtk.vtkTextActor:
    actor = vtk.vtkTextActor()
    actor.SetInput(f" {text} ")
    style = actor.GetTextProperty()
    style.SetFontSize(14)
    style.SetBold(True)
    style.SetColor(1, 1, 1)
    style.SetBackgroundColor(0.05, 0.09, 0.06)
    style.SetBackgroundOpacity(0.85)
    anchor = vtk.vtkCoordinate()
    anchor.SetCoordinateSystemToWorld()
    anchor.SetValue(*map(float, at))
    position = actor.GetPositionCoordinate()
    position.SetCoordinateSystemToDisplay()
    position.SetReferenceCoordinate(anchor)
    position.SetValue(12, -6)
    return actor


class PointMarkers:
    """Draws into a plotter; positions are in the scene's own coordinates."""

    def __init__(self, plotter, *, every_line: bool):
        self.plotter = plotter
        self.every_line = every_line  # faint lines for every point, not only the chosen one
        self.shown = {"cameras": True, "lines": True, "control": True}
        self.selected: str | None = None
        self._poses: list = []
        self._size = 1.0
        self._cameras = self._seen = self._ring = None
        self._lines: dict = {}  # point name -> actor
        self._marks: dict = {}  # point name -> (surveyed, role, camera centres, computed)
        self._pins: list = []
        self._errors: list = []  # lines from surveyed to exaggerated computed pins
        self.exaggerate = False
        self.unit = ""

    def forget(self) -> None:
        """The plotter has been cleared: nothing drawn is there any more."""
        self._cameras = self._seen = self._ring = None
        self._lines, self._marks, self._poses = {}, {}, []
        self._pins, self._errors = [], []

    def _mesh(self, points, lines, color, width):
        mesh = pv.PolyData(np.asarray(points, np.float32), lines=np.array(lines).ravel())
        return self.plotter.add_mesh(mesh, color=color, line_width=width, lighting=False,
                                     reset_camera=False, pickable=False, render=False)

    def _pyramids(self, poses: list, color: str, width: float):
        points = np.concatenate([C + self._size * _PYRAMID @ R for R, C in poses])
        lines = [(2, i * 5 + a, i * 5 + b) for i in range(len(poses)) for a, b in _EDGES]
        return self._mesh(points, lines, color, width)

    @property
    def poses(self) -> list:
        return self._poses

    def set_cameras(self, poses: list) -> None:
        """poses: (rotation world to camera, centre) each."""
        if self._cameras is not None:
            self.plotter.remove_actor(self._cameras, render=False)
            self._cameras = None
        self._poses = [(np.asarray(R, float), np.asarray(C, float)) for R, C in poses]
        if len(self._poses) > 1:  # pyramids a bit smaller than the gap between photos
            centres = np.array([C for _, C in self._poses])
            near = [np.sort(np.linalg.norm(centres - c, axis=1))[1] for c in centres[:60]]
            self._size = 0.8 * float(np.median(near))
        if self._poses:
            self._cameras = self._pyramids(self._poses, CAMERA, 1.2)

    def set_points(self, points: list, unit: str = "") -> None:
        """points: (name, role, surveyed position, [camera centres it is marked in],
        computed position or None), in the scene's coordinates, which are in unit."""
        for actor in (*self._lines.values(), *self._errors):
            self.plotter.remove_actor(actor, render=False)
        self._lines, self._marks, self._errors = {}, {}, []
        self.unit = unit
        for name, role, at, centres, computed in points:
            at = np.asarray(at, float)
            computed = None if computed is None else np.asarray(computed, float)
            centres = [np.asarray(c, float) for c in centres]
            if centres:
                ends = np.empty((2 * len(centres), 3))
                ends[0::2], ends[1::2] = at, centres
                cells = [(2, 2 * i, 2 * i + 1) for i in range(len(centres))]
                self._lines[name] = self._mesh(ends, cells, LINE, 1)
            self._marks[name] = (at, role, centres, computed)

    def _pin(self, at, outline, colour, size: float, lift: float) -> list:
        """A pin standing on at: ground ring, cone and cap, the same size at any zoom."""
        cap = [(size * x, size * (y + lift)) for x, y in outline]
        cone = [(size * x, size * y) for x, y in CONE]
        ground = [(size * x, size * y) for x, y in GROUND]
        ratio = self.plotter.interactor.devicePixelRatioF()  # Windows display scaling
        actors = [_flat(ground, "#ffffff", False, 4 * ratio), _flat(ground, colour, False, 2 * ratio),
                  _flat(cone, colour), _flat(cone, "#ffffff", False, 1.2 * ratio),
                  _flat(cap, colour), _flat(cap, "#ffffff", False, 1.8 * ratio)]
        for actor in actors:
            actor.GetPositionCoordinate().SetValue(*map(float, at))
        return actors

    def _draw_pins(self) -> None:
        renderer = self.plotter.renderer
        for actor in self._pins:
            renderer.RemoveViewProp(actor)
        for actor in self._errors:
            self.plotter.remove_actor(actor, render=False)
        self._pins, self._errors = [], []
        if not self.shown["control"]:
            return
        ratio = self.plotter.interactor.devicePixelRatioF()
        chosen = []  # added last, so it is on top
        for name, (at, role, _, computed) in self._marks.items():
            picked = name == self.selected
            size = ratio * (1.35 if picked else 1.0)
            colour, outline = {ROLE_CONTROL: (theme.CONTROL_PIN, TRIANGLE),
                               ROLE_CHECK: (theme.CHECK_PIN, SQUARE)}.get(role, (theme.OFF_PIN, SQUARE))
            actors = self._pin(at, outline, colour, size, 24)
            said = name
            if computed is not None:
                shown = computed
                if self.exaggerate:
                    shown = at + EXAGGERATE * (computed - at)
                    self._errors.append(self._mesh([at, shown], [(2, 0, 1)], theme.COMPUTED_PIN, 2 * ratio))
                actors += self._pin(shown, outline, theme.COMPUTED_PIN, 0.65 * size, 24)
                if picked:
                    off = computed - at
                    said += f"   H {np.hypot(*off[:2]):.3f}  V {off[2]:+.3f} {self.unit}"
            label = _label(said, at)
            label.GetTextProperty().SetFontSize(round((16 if picked else 14) * ratio))
            label.GetPositionCoordinate().SetValue(13 * size, 17 * size)
            (chosen if picked else self._pins).extend([*actors, label])
        self._pins += chosen
        for actor in self._pins:
            renderer.AddViewProp(actor)

    def select(self, name: str | None) -> None:
        self.selected = name
        self.apply()

    def apply(self) -> None:
        """Show what is switched on, with the chosen point and its photos lit."""
        renderer = self.plotter.renderer
        if self._cameras is not None:
            self._cameras.SetVisibility(self.shown["cameras"])
        for name, actor in self._lines.items():
            bright = name == self.selected
            actor.SetVisibility(self.shown["lines"] and (bright or self.every_line))
            actor.prop.color = BRIGHT if bright else LINE
            actor.prop.opacity = 1.0 if bright else (0.08 if self.selected else 0.3)
            actor.prop.line_width = 2.5 if bright else 1
        self._draw_pins()
        if self._ring is not None:
            renderer.RemoveViewProp(self._ring)
            self._ring = None
        if self._seen is not None:
            self.plotter.remove_actor(self._seen, render=False)
            self._seen = None
        if self.selected in self._marks and self.shown["control"]:
            at, _, centres, _ = self._marks[self.selected]
            ratio = self.plotter.interactor.devicePixelRatioF()
            self._ring = _flat([(ratio * x, ratio * y) for x, y in RING], BRIGHT, False, 3 * ratio)
            self._ring.GetPositionCoordinate().SetValue(*map(float, at))
            renderer.AddViewProp(self._ring)
            seen = [(R, C) for R, C in self._poses
                    if any(np.allclose(C, c) for c in centres)]
            if seen and self.shown["cameras"]:
                self._seen = self._pyramids(seen, BRIGHT, 2.5)
        self.plotter.render()

    def solid(self, on: bool) -> None:
        """Hide or show the cameras and lines, so a click isn't read as landing on one."""
        for actor in (self._cameras, self._seen, *self._lines.values(), *self._errors):
            if actor is None:
                continue
            if on:
                actor.SetVisibility(getattr(actor, "_was_shown", True))
            else:
                actor._was_shown = bool(actor.GetVisibility())
                actor.SetVisibility(False)

    def at(self, pos) -> str | None:
        """The point under the cursor (widget coordinates)."""
        if not self.shown["control"]:
            return None
        widget = self.plotter.interactor
        ratio = widget.devicePixelRatioF()
        x, y = pos.x() * ratio, (widget.height() - pos.y()) * ratio
        renderer = self.plotter.renderer
        best, found = 16 * ratio, None
        for name, (where, *_) in self._marks.items():
            renderer.SetWorldPoint(*map(float, where), 1.0)
            renderer.WorldToDisplay()
            px, py, _ = renderer.GetDisplayPoint()
            # the tip or the cap of its pin
            distance = min(float(np.hypot(px - x, py + up * ratio - y)) for up in (0, 24))
            if distance < best:
                best, found = distance, name
        return found
