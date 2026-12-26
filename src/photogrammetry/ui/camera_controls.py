"""Mouse and key controls for the 3D viewers.

Left drag moves, the wheel zooms to the cursor, a wheel press (or left and right
together) rotates around the spot under the cursor, right drag zooms smoothly.
Rotation is a turntable: the ground never tilts sideways.
"""

from __future__ import annotations

import math

import numpy as np
import pyvista as pv
import vtk
from PySide6.QtCore import QEvent, QObject, QPointF, Qt, QTimer, QVariantAnimation

SLOP = 4  # pixels a click may wander
MARK = "#3ddc63"
_TURN = 0.006  # radians per pixel
_UP = np.array([0.0, 0.0, 1.0])
VIEWS = {"top": (0.0, 0.0, 1.0), "front": (0.0, -1.0, 0.12), "side": (1.0, 0.0, 0.12),
         "fit": (-0.55, -1.0, 0.75)}
_KEYS = {Qt.Key.Key_7: "top", Qt.Key.Key_1: "front", Qt.Key.Key_3: "side", Qt.Key.Key_C: "fit"}


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _turned(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1 - c)


def screen_lines(cells: list, colour: str, width: float) -> vtk.vtkActor2D:
    """Lines of fixed size on screen. cells: lists of (x, y) pixel offsets."""
    points, lines = vtk.vtkPoints(), vtk.vtkCellArray()
    for cell in cells:
        ids = [points.InsertNextPoint(float(x), float(y), 0) for x, y in cell]
        lines.InsertNextCell(len(ids), ids)
    data = vtk.vtkPolyData()
    data.SetPoints(points)
    data.SetLines(lines)
    mapper = vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(data)
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*pv.Color(colour).float_rgb)
    actor.GetProperty().SetLineWidth(width)
    return actor


def _circle(radius: float) -> list:
    return [(radius * math.cos(a), radius * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 33)]


class Controls(QObject):
    """Takes over a plotter's mouse and keys.

    points() gives the cloud (n by 3) to grab, or surface(pos) the exact spot
    under a screen position. clicked(pos, button) gets plain clicks, key(event)
    other key presses, and may_center() says whether double-click may move.
    """

    def __init__(self, plotter, *, points=None, surface=None, clicked=None, key=None,
                 may_center=None, double_clicked=None):
        super().__init__(plotter)
        self.frame = None  # gives the box that Top, Front, Side and Fit should show
        self._double = double_clicked or (lambda: None)
        self.plotter = plotter
        self.widget = plotter.interactor
        self._points = points or (lambda: None)
        self._surface = surface or (lambda pos: None)
        self._clicked = clicked or (lambda pos, button: None)
        self._key = key or (lambda event: False)
        self._may_center = may_center or (lambda: True)
        self._press: QPointF | None = None
        self._last = QPointF()
        self._click = None  # the button, while the press can still be a click
        self._moving = False
        self._pivot: np.ndarray | None = None
        self._spot: np.ndarray | None = None  # the last spot found
        self._mark = self._wheel_spot = None
        self._animation: QVariantAnimation | None = None
        self._wheel = QTimer(self, singleShot=True, interval=250)
        self._wheel.timeout.connect(self._finish_wheel)
        self._north = None
        plotter.renderer.AddObserver("StartEvent", lambda *_: self._point_north())
        self.widget.installEventFilter(self)

    @property
    def busy(self) -> bool:
        """Whether the view is being dragged or wheeled right now."""
        return self._moving or self._wheel.isActive()

    # The camera -------------------------------------------------------------

    def _basis(self):
        """Eye position and the screen's right, up and towards-the-viewer directions."""
        camera = self.plotter.camera
        eye = np.array(camera.position, float)
        back = _unit(eye - np.array(camera.focal_point, float))
        right = _unit(np.cross(np.array(camera.up, float), back))
        return eye, right, np.cross(back, right), back

    def _place(self, eye, up, back, towards=None) -> None:
        camera = self.plotter.camera
        depth = float(np.dot(eye - towards, back)) if towards is not None else 0.0
        if depth <= 0:
            depth = float(np.linalg.norm(np.subtract(camera.position, camera.focal_point)))
        camera.position = tuple(eye)
        camera.focal_point = tuple(eye - back * depth)
        camera.up = tuple(up)
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def _focal_px(self) -> float:
        return self.widget.height() / 2 / math.tan(math.radians(self.plotter.camera.view_angle) / 2)

    def _size(self) -> float:
        b = self.plotter.renderer.bounds
        return max(math.dist(b[0::2], b[1::2]), 1.0)

    def view(self, name: str) -> None:
        """Top, front, side or fit: the whole scene from a set direction."""
        self._stop()
        b = (self.frame() if self.frame else None) or self.plotter.renderer.bounds
        centre = (np.array(b[0::2]) + np.array(b[1::2])) / 2
        back = _unit(np.array(VIEWS[name]))
        right = np.array([1.0, 0.0, 0.0]) if name == "top" else _unit(np.cross(_UP, back))
        camera = self.plotter.camera
        camera.focal_point = tuple(centre)
        camera.position = tuple(centre + back * self._size())
        camera.up = tuple(np.cross(back, right))
        self.plotter.renderer.reset_camera(render=False, bounds=b)
        camera.zoom(1.25)
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def move(self, dx: float, dy: float, pivot: np.ndarray) -> None:
        """Slide so the grabbed spot stays under the cursor."""
        eye, right, up, back = self._basis()
        depth = max(float(np.dot(eye - pivot, back)), self._size() * 1e-4)
        eye = eye + (-right * dx + up * dy) * depth / self._focal_px()
        self._place(eye, up, back, pivot)

    def rotate(self, dx: float, dy: float, pivot: np.ndarray) -> None:
        eye, right, up, back = self._basis()
        spin = -dx * _TURN
        arm = _turned(eye - pivot, _UP, spin)
        right, up, back = (_turned(v, _UP, spin) for v in (right, up, back))
        now = math.asin(min(max(float(back[2]), -1.0), 1.0))
        tilt = -(min(max(now + dy * _TURN, 0.02), math.pi / 2) - now)
        arm, up, back = (_turned(v, right, tilt) for v in (arm, up, back))
        self._place(pivot + arm, up, back, pivot)

    def zoom(self, factor: float, pivot: np.ndarray) -> None:
        """Above 1 comes closer to the pivot, which stays where it is on screen."""
        eye, _, up, back = self._basis()
        away = float(np.linalg.norm(eye - pivot))
        size = self._size()
        closest, farthest = size * 2e-3, size * 8
        factor = min(max(factor, away / max(farthest, away)), max(away / closest, 1.0))
        self._place(eye + (pivot - eye) * (1 - 1 / factor), up, back, pivot)

    def center_on(self, spot: np.ndarray) -> None:
        """Glide until the spot is in the middle, a good deal closer."""
        self._stop()
        eye, _, up, back = self._basis()
        away = max(self._size() * 0.02, float(np.linalg.norm(spot - eye)) * 0.55)
        target = spot + back * away
        self._animation = QVariantAnimation(self, duration=220)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(1.0)
        self._animation.valueChanged.connect(
            lambda t: self._place(eye + (target - eye) * (t * t * (3 - 2 * t)), up, back, spot))
        self._animation.start()

    def _stop(self) -> None:
        if self._animation is not None:
            self._animation.stop()
            self._animation = None

    # The spot under the cursor ------------------------------------------------

    def spot(self, pos: QPointF) -> np.ndarray:
        """The frontmost point near the cursor; else the ground; else the last spot."""
        eye, right, up, back = self._basis()
        focal = self._focal_px()
        width, height = self.widget.width(), self.widget.height()
        ray = _unit(right * (pos.x() - width / 2) / focal + up * (height / 2 - pos.y()) / focal - back)
        found = self._surface(pos)
        points = self._points()
        if found is None and points is not None and len(points):
            v = points - eye.astype(np.float32)
            depth = -(v @ back.astype(np.float32))
            front = depth > self._size() * 1e-4
            safe = np.where(front, depth, 1.0)
            u = (v @ right.astype(np.float32)) * focal / safe + (width / 2 - pos.x())
            w = height / 2 - (v @ up.astype(np.float32)) * focal / safe - pos.y()
            apart = np.where(front, u * u + w * w, np.inf)
            near = np.flatnonzero(apart < 64)
            if len(near):
                found = points[near[np.argmin(depth[near])]]
            elif apart.min() < 3600:
                found = points[np.argmin(apart)]
        if found is None and points is not None and len(points) and ray[2] < -0.02:
            ground = float(np.median(points[:: max(1, len(points) // 10_000), 2]))
            reach = (ground - eye[2]) / ray[2]
            if 0 < reach < self._size() * 3:
                found = eye + ray * reach
        if found is None:
            last = self._spot if self._spot is not None else np.array(self.plotter.camera.focal_point)
            found = eye + ray * max(float(np.linalg.norm(last - eye)), self._size() * 0.02)
        self._spot = np.array(found, float)
        return self._spot

    # What shows while dragging --------------------------------------------------

    def _show(self, kind: str | None, at: np.ndarray | None = None) -> None:
        if self._mark is not None:
            self.plotter.renderer.RemoveViewProp(self._mark)
            self._mark = None
        if kind:
            r = self.widget.devicePixelRatioF()
            cells = ([_circle(13 * r), _circle(3 * r)] if kind == "turn" else
                     [[(-9 * r, 0), (9 * r, 0)], [(0, -9 * r), (0, 9 * r)]])
            self._mark = screen_lines(cells, MARK, 2.5 * r)
            self._mark.GetPositionCoordinate().SetCoordinateSystemToWorld()
            self._mark.GetPositionCoordinate().SetValue(*map(float, at))
            self.plotter.renderer.AddViewProp(self._mark)

    def _point_north(self) -> None:
        """A small arrow in the top right corner."""
        renderer = self.plotter.renderer
        if self._north is not None:
            for actor in self._north:
                renderer.RemoveViewProp(actor)
        _, right, up, _ = self._basis()
        r = self.widget.devicePixelRatioF()
        x, y = right[1] * 22 * r, up[1] * 22 * r  # where north (+y) points on screen
        shaft = screen_lines([[(-x * 0.7, -y * 0.7), (x * 0.5, y * 0.5)]], "#ff7a1a", 3 * r)
        label = vtk.vtkTextActor()
        label.SetInput("N")
        style = label.GetTextProperty()
        style.SetFontSize(round(13 * r))
        style.SetBold(True)
        style.SetColor(1, 1, 1)
        style.SetJustificationToCentered()
        style.SetVerticalJustificationToCentered()
        width, height = renderer.GetSize()
        centre = width - 40 * r, height - 40 * r
        shaft.SetPosition(*centre)
        label.SetPosition(centre[0] + x, centre[1] + y)
        self._north = (shaft, label)
        for actor in self._north:
            renderer.AddViewProp(actor)

    # Events -------------------------------------------------------------------

    def _kind(self, buttons) -> str | None:
        left, right = (bool(buttons & b) for b in (Qt.MouseButton.LeftButton,
                                                   Qt.MouseButton.RightButton))
        if (left and right) or buttons & Qt.MouseButton.MiddleButton:
            return "turn"
        return "move" if left else "zoom" if right else None

    def _finish_wheel(self) -> None:
        if self._press is None:
            self._show(None)
            self.plotter.render()

    def _release(self) -> None:
        self._press = self._pivot = self._click = None
        self._moving = False
        self._show(None)
        self.plotter.render()

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
            self._stop()
            self.widget.setFocus()
            first = self._press is None
            self._press = self._last = event.position()
            self._click = event.button() if first else None
            self._moving = not first  # a second button changes what the drag does
            self._pivot = None
            if (kind == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton
                    and self._may_center()):
                self._click = None
                self.center_on(self.spot(event.position()))
            elif kind == QEvent.Type.MouseButtonDblClick:
                self._click = None
                if event.button() == Qt.MouseButton.LeftButton:
                    self._double()
            return True
        if kind == QEvent.Type.MouseMove:
            drag = self._kind(event.buttons())
            if self._press is None or drag is None:
                return True
            pos = event.position()
            if not self._moving and (pos - self._press).manhattanLength() <= SLOP:
                return True
            self._moving = True
            self._click = None
            if self._pivot is None:
                self._stop()
                self._pivot = self.spot(self._press)
                self._last = self._press
            step = pos - self._last
            self._last = pos
            self._show(drag, self._pivot)
            if drag == "move":
                self.move(step.x(), step.y(), self._pivot)
            elif drag == "turn":
                self.rotate(step.x(), step.y(), self._pivot)
            else:
                self.zoom(math.exp(-step.y() * _TURN), self._pivot)
            return True
        if kind == QEvent.Type.MouseButtonRelease:
            click = self._click == event.button()
            if event.buttons() == Qt.MouseButton.NoButton:
                self._release()
                if click:
                    self._clicked(event.position(), event.button())
            elif self._press is not None:  # carry on with the buttons still held
                self._press = self._last = event.position()
                self._pivot, self._click, self._moving = None, None, True
            return True
        if kind == QEvent.Type.Wheel:
            turns = event.angleDelta().y() / 120
            if turns:
                self._stop()
                if not self._wheel.isActive() or self._mark is None:
                    self._wheel_spot = self.spot(event.position())
                    self._show("move", self._wheel_spot)
                self._wheel.start()
                self.zoom(math.exp(0.18 * turns), self._wheel_spot)
            return True
        if kind == QEvent.Type.ContextMenu:
            return True
        if kind == QEvent.Type.KeyPress:
            if not self._key(event) and event.key() in _KEYS:
                self.view(_KEYS[event.key()])
            return True
        if kind == QEvent.Type.FocusOut and self._press is not None:
            self._release()
        return False
