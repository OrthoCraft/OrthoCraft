"""Control and check points in a 3D view, with the cameras and the lines to them."""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk

from photogrammetry.core.project import ROLE_CHECK, ROLE_CONTROL

CAMERA, LINE, BRIGHT = "#5aa9ff", "#ff9a3c", "#ffe14d"
CONTROL, CHECK, OFF = "#22c55e", "#2f8cff", "#9aa39c"
TRIANGLE = ((0, 11), (-10, -7), (10, -7))
SQUARE = ((-7, -7), (7, -7), (7, 7), (-7, 7))
RING = tuple((22 * np.cos(a), 22 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 33)[:-1])
EDGE = "#10180f"  # around the yellow, so it reads on grass and on pale pavement
_PYRAMID = np.array([[0, 0, 0], [-.7, -.5, 1], [.7, -.5, 1], [.7, .5, 1], [-.7, .5, 1]])
_EDGES = ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1))


def _flat(outline, colour, fill=True) -> vtk.vtkActor2D:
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
    actor.GetProperty().SetLineWidth(3)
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
        self._cameras = self._seen = None
        self._picked: list = []  # the halo and larger marker of the chosen point
        self._lines: dict = {}  # point name -> actor
        self._marks: dict = {}  # point name -> (position, actors, camera centres)

    def forget(self) -> None:
        """The plotter has been cleared: nothing drawn is there any more."""
        self._cameras = self._seen = None
        self._picked = []
        self._lines, self._marks, self._poses = {}, {}, []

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

    def set_points(self, points: list) -> None:
        """points: (name, role, position, [camera centres it is marked in])."""
        renderer = self.plotter.renderer
        for actor in self._picked:
            renderer.RemoveViewProp(actor)
        self._picked = []
        for actor in self._lines.values():
            self.plotter.remove_actor(actor, render=False)
        for _, actors, _, _ in self._marks.values():
            for actor in actors:
                renderer.RemoveViewProp(actor)
        self._lines, self._marks = {}, {}
        for name, role, at, centres in points:
            colour = {ROLE_CONTROL: CONTROL, ROLE_CHECK: CHECK}.get(role)
            outline, colour = (TRIANGLE, colour) if colour else (SQUARE, OFF)
            shape = _flat(outline, colour)
            shape.GetPositionCoordinate().SetValue(*map(float, at))
            label = _label(name, at)
            for actor in (shape, label):
                renderer.AddViewProp(actor)
            centres = [np.asarray(c, float) for c in centres]
            if centres:
                ends = np.empty((2 * len(centres), 3))
                ends[0::2], ends[1::2] = at, centres
                cells = [(2, 2 * i, 2 * i + 1) for i in range(len(centres))]
                self._lines[name] = self._mesh(ends, cells, LINE, 1)
            self._marks[name] = (np.asarray(at, float), (shape, label), centres,
                                 (outline, colour))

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
        for actor in self._picked:
            renderer.RemoveViewProp(actor)
        self._picked = []
        if self._seen is not None:
            self.plotter.remove_actor(self._seen, render=False)
            self._seen = None
        chosen = self.selected in self._marks
        for name, (_, (shape, label), _, _) in self._marks.items():
            picked = name == self.selected
            faded = 0.55 if chosen and not picked else 1.0
            shape.GetProperty().SetOpacity(faded)
            style = label.GetTextProperty()
            style.SetOpacity(faded)
            style.SetBackgroundColor(*pv.Color(BRIGHT if picked else EDGE).float_rgb)
            style.SetColor(*pv.Color(EDGE if picked else "white").float_rgb)
            style.SetBackgroundOpacity(1.0 if picked else 0.85 * faded)
            style.SetFontSize(17 if picked else 14)
            label.GetPositionCoordinate().SetValue(26 if picked else 12, -8 if picked else -6)
            for actor in (shape, label):
                actor.SetVisibility(self.shown["control"])
        if chosen and self.shown["control"]:
            at, (_, label), centres, (outline, colour) = self._marks[self.selected]
            halo = []
            for shade, width in ((EDGE, 9), (BRIGHT, 5)):
                ring = _flat(RING, shade, fill=False)
                ring.GetProperty().SetLineWidth(width)
                halo.append(ring)
            big = [(1.45 * x, 1.45 * y) for x, y in outline]
            edge = _flat(big, EDGE, fill=False)
            self._picked = [*halo, _flat(big, colour), edge]
            for actor in self._picked:
                actor.GetPositionCoordinate().SetValue(*map(float, at))
                renderer.AddViewProp(actor)
            renderer.RemoveViewProp(label)  # added again, to sit on top of everything
            renderer.AddViewProp(label)
            seen = [(R, C) for R, C in self._poses
                    if any(np.allclose(C, c) for c in centres)]
            if seen and self.shown["cameras"]:
                self._seen = self._pyramids(seen, BRIGHT, 2.5)
        self.plotter.render()

    def solid(self, on: bool) -> None:
        """Hide or show the cameras and lines, so a click isn't read as landing on one."""
        for actor in (self._cameras, self._seen, *self._lines.values()):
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
        for name, (where, _, _) in self._marks.items():
            renderer.SetWorldPoint(*map(float, where), 1.0)
            renderer.WorldToDisplay()
            px, py, _ = renderer.GetDisplayPoint()
            distance = float(np.hypot(px - x, py - y))
            if distance < best:
                best, found = distance, name
        return found
