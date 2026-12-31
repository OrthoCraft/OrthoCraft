"""Profile: a slice through the point cloud along a line clicked in the 3D View, seen from the side."""

from __future__ import annotations

import numpy as np
import vtk
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel,
                               QSizePolicy, QVBoxLayout, QWidget)

from . import cloud_view
from .widgets import button, chip, muted

BACK = "#171a1d"
GRID, TEXT, RULER = "#343a40", "#aab2ba", "#ffd23f"
LINE = "#ffd23f"
HINT = "Click in the 3D view where the profile starts."
LEFT, BOTTOM = 62, 24  # room for the elevation and distance labels


def cut(model, a, b, width: float, hidden: set[int]):
    """(indexes, distance along) of the points within width / 2 of the plan line a-b."""
    xyz, tiles = np.asarray(model.data.points), model.tiles
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    length = float(np.linalg.norm(b - a))
    along = (b - a) / max(length, 1e-9)
    low, high = np.minimum(a, b) - width, np.maximum(a, b) + width
    near = np.flatnonzero((tiles.high[:, :2] >= low).all(1) & (tiles.low[:, :2] <= high).all(1))
    index, distance = [], []
    for i in near:
        start, end = int(tiles.start[i]), int(tiles.start[i + 1])
        d = xyz[start:end, :2] - a.astype(np.float32)
        t = d[:, 0] * np.float32(along[0]) + d[:, 1] * np.float32(along[1])
        s = d[:, 1] * np.float32(along[0]) - d[:, 0] * np.float32(along[1])
        keep = (t >= 0) & (t <= length) & (np.abs(s) <= width / 2)
        drawn = cloud_view.shown(model, hidden, slice(start, end))
        if drawn is not None:
            keep &= drawn
        found = np.flatnonzero(keep)
        index.append(found + start)
        distance.append(t[found])
    if not index:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    return np.concatenate(index), np.concatenate(distance)


def _step(span: float, wanted: int) -> float:
    """A round grid spacing: 1, 2 or 5 times a power of ten."""
    raw = max(span, 1e-9) / max(wanted, 1)
    size = 10.0 ** np.floor(np.log10(raw))
    return float(next(m for m in (1, 2, 5, 10) if m * size >= raw) * size)


class Plot(QWidget):
    """Distance across, elevation up. Drag to move, wheel to zoom, two clicks to measure."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(120)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.distance = np.zeros(0)
        self.z = np.zeros(0)
        self.rgb = np.zeros((0, 3), np.uint8)
        self.length = 0.0
        self.unit = ""
        self.exaggeration = 1.0
        self.message = ""
        self.center = np.array([0.0, 0.0])
        self.scale = 1.0  # pixels per unit across
        self.ruler: list = []  # up to two (distance, elevation)
        self._cursor: QPointF | None = None
        self._press: QPointF | None = None
        self._dragged = False
        self._fitted = True

    def set_points(self, distance, z, rgb, length: float, keep_view: bool = False):
        self.distance, self.z, self.rgb, self.length = distance, z, rgb, length
        if not keep_view:
            self.ruler = []
            self.fit()
        self.update()

    def _area(self) -> tuple[float, float]:
        return max(self.width() - LEFT - 8, 10), max(self.height() - BOTTOM - 8, 10)

    def fit(self):
        self._fitted = True
        w, h = self._area()
        if len(self.z):
            low, high = float(self.z.min()), float(self.z.max())
        else:
            low, high = 0.0, 1.0
        self.center = np.array([self.length / 2, (low + high) / 2])
        self.scale = 0.95 * min(w / max(self.length, 1e-6),
                                h / max((high - low) * self.exaggeration, 1e-6))
        self.update()

    def to_screen(self, distance, z):
        w, h = self._area()
        x = LEFT + w / 2 + (distance - self.center[0]) * self.scale
        y = 4 + h / 2 - (z - self.center[1]) * self.scale * self.exaggeration
        return x, y

    def to_data(self, pos: QPointF) -> np.ndarray:
        w, h = self._area()
        return np.array([self.center[0] + (pos.x() - LEFT - w / 2) / self.scale,
                         self.center[1] - (pos.y() - 4 - h / 2) / (self.scale * self.exaggeration)])

    def _snap(self, pos: QPointF) -> np.ndarray:
        """The point under the cursor, or the cursor's own place where there is none."""
        if len(self.z):
            x, y = self.to_screen(self.distance, self.z)
            apart = (x - pos.x()) ** 2 + (y - pos.y()) ** 2
            i = int(apart.argmin())
            if apart[i] <= 64:
                return np.array([self.distance[i], self.z[i]])
        return self.to_data(pos)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    def wheelEvent(self, event):
        before = self.to_data(event.position())
        self.scale *= 1.0015 ** event.angleDelta().y()
        self.center += before - self.to_data(event.position())
        self._fitted = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.ruler = []
            self.update()
        else:
            self._press, self._dragged = event.position(), False

    def mouseMoveEvent(self, event):
        self._cursor = event.position()
        if self._press is not None:
            moved = event.position() - self._press
            if self._dragged or abs(moved.x()) + abs(moved.y()) > 4:
                self.center[0] -= moved.x() / self.scale
                self.center[1] += moved.y() / (self.scale * self.exaggeration)
                self._press, self._dragged, self._fitted = event.position(), True, False
        self.update()

    def mouseReleaseEvent(self, event):
        if self._press is not None and not self._dragged:
            if len(self.ruler) == 2:
                self.ruler = []
            self.ruler.append(self._snap(event.position()))
            self.update()
        self._press = None

    def leaveEvent(self, event):
        self._cursor = None
        self.update()

    def paintEvent(self, event):
        w, h = self.width(), self.height()
        ratio = self.devicePixelRatioF()
        image = np.empty((round(h * ratio), round(w * ratio), 3), np.uint8)
        image[:] = QColor(BACK).getRgb()[:3]
        self._draw_grid_lines(image, ratio)
        if len(self.z):
            x, y = self.to_screen(self.distance, self.z)
            dot = max(round(2 * ratio), 2)
            col, row = np.round(x * ratio).astype(np.int64), np.round(y * ratio).astype(np.int64)
            on = ((col >= LEFT * ratio) & (col < image.shape[1] - dot) & (row >= 0)
                  & (row < (h - BOTTOM) * ratio - dot))
            col, row, rgb = col[on], row[on], self.rgb[on]
            for dy in range(dot):
                for dx in range(dot):
                    image[row + dy, col + dx] = rgb
        picture = QImage(image.data, image.shape[1], image.shape[0], 3 * image.shape[1],
                         QImage.Format.Format_RGB888)
        picture.setDevicePixelRatio(ratio)
        qp = QPainter(self)
        qp.drawImage(0, 0, picture)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_labels(qp)
        self._draw_ruler(qp)
        if self.message:
            qp.setPen(QColor(TEXT))
            qp.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, self.message)

    def _ticks(self):
        low = self.to_data(QPointF(LEFT, self.height() - BOTTOM))
        high = self.to_data(QPointF(self.width(), 0))
        across = _step(high[0] - low[0], max(int(self.width() / 90), 2))
        up = _step(high[1] - low[1], max(int(self.height() / 45), 2))
        return (across, np.arange(np.ceil(low[0] / across), np.floor(high[0] / across) + 1) * across,
                up, np.arange(np.ceil(low[1] / up), np.floor(high[1] / up) + 1) * up)

    def _draw_grid_lines(self, image, ratio):
        if not len(self.z):
            return
        _, across, _, up = self._ticks()
        color = QColor(GRID).getRgb()[:3]
        bottom = int((self.height() - BOTTOM) * ratio)
        for d in across:
            col = int(self.to_screen(d, 0.0)[0] * ratio)
            if LEFT * ratio <= col < image.shape[1]:
                image[:bottom, col] = color
        for z in up:
            row = int(self.to_screen(0.0, z)[1] * ratio)
            if 0 <= row < bottom:
                image[row, int(LEFT * ratio):] = color

    def _draw_labels(self, qp):
        if not len(self.z):
            return
        across, distances, up, heights = self._ticks()
        qp.setPen(QColor(TEXT))
        for d in distances:
            x = self.to_screen(d, 0.0)[0]
            if LEFT + 20 <= x <= self.width() - 20:
                qp.drawText(QRectF(x - 40, self.height() - BOTTOM + 3, 80, 16),
                            Qt.AlignmentFlag.AlignCenter,
                            f"{d + 0.0:,.{max(0, -int(np.floor(np.log10(across))))}f}")
        for z in heights:
            y = self.to_screen(0.0, z)[1]
            if 8 <= y <= self.height() - BOTTOM - 8:
                qp.drawText(QRectF(0, y - 8, LEFT - 6, 16),
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                            f"{z + 0.0:,.{max(0, -int(np.floor(np.log10(up))))}f}")

    def _draw_ruler(self, qp):
        ends = list(self.ruler)
        if len(ends) == 1 and self._cursor is not None:
            ends.append(self._snap(self._cursor))
        spots = [QPointF(*(float(v) for v in self.to_screen(*e))) for e in ends]
        qp.setPen(QPen(QColor(RULER), 1.5))
        for spot in spots:
            qp.drawEllipse(spot, 3.5, 3.5)
        text = ""
        if len(spots) == 2:
            qp.drawLine(*spots)
            run, rise = ends[1] - ends[0]
            text = f"Across {abs(run):.2f} {self.unit}    Up {rise:+.2f} {self.unit}"
            if abs(run) > 1e-6:
                text += f"    Slope {abs(rise / run):.0%}"
        elif self._cursor is not None and len(self.z) and self._cursor.x() > LEFT:
            d, z = self._snap(self._cursor)
            text = f"At {d:,.2f} {self.unit}    El. {z:,.2f}"
        if text:
            box = qp.fontMetrics().boundingRect(text).adjusted(-6, -3, 6, 3)
            box.moveCenter(QPointF(self.width() / 2, 14).toPoint())
            qp.fillRect(box, QColor(13, 28, 20, 230))
            qp.setPen(QColor("#ffffff"))
            qp.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class Panel(QWidget):
    """The profile and its controls: under the 3D view, or in its own window."""

    closed = Signal()

    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 4, 0, 0)
        box.setSpacing(4)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Width"))
        self.band = QDoubleSpinBox()
        self.band.setDecimals(2)
        self.band.setRange(0.05, 20.0)
        self.band.setSingleStep(0.1)
        self.band.setToolTip("How wide a slice of the cloud is shown, half on each side of the line.")
        bar.addWidget(self.band)
        bar.addWidget(QLabel("Height Scale"))
        self.tall = QComboBox()
        for times in (1, 2, 5, 10):
            self.tall.addItem(f"{times}\u00d7", times)
        self.tall.setToolTip("1\u00d7 shows true shapes. Higher stretches heights so small ones show.")
        bar.addWidget(self.tall)
        self.plot = Plot()
        bar.addWidget(button("Fit", self.plot.fit))
        bar.addWidget(button("Copy Image", lambda: QApplication.clipboard().setPixmap(self.plot.grab())))
        self.pop = button("Pop Out", lambda: None)
        bar.addWidget(self.pop)
        bar.addWidget(button("Close", self.closed.emit))
        self.info = muted()
        self.info.setWordWrap(False)
        self.info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar.addWidget(self.info, 1)
        for widget in self.findChildren(QWidget):
            if hasattr(widget, "setCheckable"):
                widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        box.addLayout(bar)
        box.addWidget(self.plot, 1)

    def closeEvent(self, event):
        event.ignore()
        self.closed.emit()


class Profile(QObject):
    """Belongs to a 3D view: its button, its line in the view and its panel."""

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.button = chip("Profile")
        self.button.setAutoExclusive(False)
        self.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space belongs to drawing
        self.button.setToolTip("Cut a slice through the point cloud and see it from the side.")
        self.button.toggled.connect(self._show)
        self.panel = Panel()
        self.panel.hide()
        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self.panel, self.leave)
        escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)  # popped out too
        self.panel.closed.connect(lambda: self.button.setChecked(False))
        self.panel.band.valueChanged.connect(lambda _: self.refresh(keep_view=True))
        self.panel.tall.currentIndexChanged.connect(self._stretch)
        self.panel.pop.clicked.connect(lambda _=False: self._pop())
        self.ends: list = []  # world (e, n, z) of the start and end
        self._loose: list | None = None  # the end following the cursor, before it is clicked
        self._pointer: QPointF | None = None
        self._follow = QTimer(self, singleShot=True, interval=30)
        self._follow.timeout.connect(self._stretch_line)
        self._actors: list = []
        self._unit = None

    # Showing ----------------------------------------------------------------

    def _show(self, on: bool):
        if not on:
            if self.started:
                self._empty()
            self.panel.hide()
            self._draw_line()
            return
        unit = self.view.state.project.crs.unit
        if unit != self._unit:
            self._unit = unit
            self.panel.band.setSuffix(" m" if unit == "m" else " ft")
            self.panel.band.setValue(0.15 if unit == "m" else 0.5)
            self.panel.plot.unit = "m" if unit == "m" else "ft"
        self.panel.show()
        if not self.panel.isWindow():
            split = self.view.split
            split.setSizes([max(split.height() // 2, 1)] * 2)
        if not self.ends:
            self._say(HINT)
        self.refresh()

    def _pop(self):
        if self.panel.isWindow():
            self.view.split.addWidget(self.panel)
            self.panel.pop.setText("Pop Out")
            self.panel.show()
            self.view.split.setSizes([max(self.view.split.height() // 2, 1)] * 2)
        else:
            self.panel.setParent(self.view.window(), Qt.WindowType.Window)
            self.panel.setWindowTitle("Profile")
            self.panel.resize(1000, 480)
            self.panel.pop.setText("Dock")
            self.panel.show()

    def _stretch(self, _):
        self.panel.plot.exaggeration = float(self.panel.tall.currentData())
        self.panel.plot.fit()

    # Picking the line -------------------------------------------------------

    @property
    def open(self) -> bool:
        """Showing, so clicks in the 3D view draw profiles."""
        return self.button.isChecked()

    @property
    def started(self) -> bool:
        """The start is clicked and the end is not."""
        return len(self.ends) == 1

    def click(self, pos: QPointF):
        """The start of a new profile, or the end of the one started."""
        if self.view.model is None:
            return
        at = self.view.place_at(pos, self.ends[0][2] if self.started else None)
        if at is None:
            return
        if self.started:
            self.ends.append(at)
            self._loose = None
            self.refresh()
        else:
            self._empty()
            self.ends = [at]
            self._draw_line()
            self._say("Click the end of the profile.")

    def hover(self, pos: QPointF):
        """Between the two clicks the line runs from the start to the cursor."""
        if self.open and self.started:
            self._pointer = pos
            if not self._follow.isActive():
                self._follow.start()

    def _stretch_line(self):
        if not (self.open and self.started and self.view.model is not None):
            return
        at = self.view._on_plane(self._pointer, self.ends[0][2])
        if at is not None:
            self._loose = at
            self._draw_line()

    def cancel(self) -> bool:
        """Esc: take the profile away. False if there was none."""
        if not (self.open and self.ends):
            return False
        self._empty()
        self._say(HINT)
        return True

    def leave(self) -> bool:
        """Esc: out of Profile, line and all. False if it wasn't on."""
        if not self.open:
            return False
        self._empty()
        self.button.setChecked(False)
        return True

    def _say(self, text: str):
        self.panel.plot.message = text
        self.panel.plot.update()

    def _empty(self):
        """No line, no slice, no measurement."""
        self.ends = []
        self._loose = None
        self.panel.plot.set_points(np.zeros(0), np.zeros(0), np.zeros((0, 3), np.uint8), 0.0)
        self.panel.info.setText("")
        self._draw_line()

    def clear(self):
        """Another project: its coordinates mean nothing here."""
        self.ends = []
        self._unit = None
        self.button.setChecked(False)

    # The slice --------------------------------------------------------------

    def refresh(self, keep_view: bool = False):
        """Cut again: the line, width, cloud, colours or classes changed."""
        if self.panel.isHidden():
            return
        self._draw_line()
        model, plot = self.view.model, self.panel.plot
        if len(self.ends) < 2:
            return
        none = np.zeros(0), np.zeros(0), np.zeros((0, 3), np.uint8)
        if model is None or model.tiles is None:
            plot.set_points(*none, 0.0)
            self._say("Profiles are cut from point clouds. Open the Dense Cloud.")
            return
        a, b = (np.array(end, float) - model.origin for end in self.ends)
        length = float(np.linalg.norm(b[:2] - a[:2]))
        index, distance = cut(model, a, b, self.panel.band.value(), self.view.cloud_panel.hidden())
        z = np.asarray(model.data.points)[index, 2].astype(float) + model.origin[2]
        rgb = cloud_view.colors(model, self.view.cloud_panel.mode, self.view.smooth.isChecked(),
                                index, self.view._heights)
        if rgb is None:
            rgb = np.full((len(index), 3), 184, np.uint8)
        plot.message = "" if len(index) else "No points along this line."
        plot.set_points(distance.astype(float), z, np.asarray(rgb, np.uint8), length, keep_view)
        self.panel.info.setText(f"{len(index):,} points over {length:,.1f} {plot.unit}")

    # The line in the 3D view ------------------------------------------------

    def _draw_line(self):
        view = self.view
        if view._top is not None:
            for actor in self._actors:
                view._top.RemoveViewProp(actor)
        self._actors = []
        if view.model is not None and self.ends and not self.panel.isHidden():
            top = view._top_layer()
            loose = [self._loose] if self._loose and len(self.ends) == 1 else []
            points = view._local(self.ends + loose)
            ratio = view.plotter.interactor.devicePixelRatioF()
            spots = vtk.vtkPoints()
            for p in points:
                spots.InsertNextPoint(*(float(v) for v in p))
            cells = vtk.vtkCellArray()
            data = vtk.vtkPolyData()
            data.SetPoints(spots)
            if len(points) == 2:
                cells.InsertNextCell(2, [0, 1])
                data.SetLines(cells)
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputData(data)
                line = vtk.vtkActor()
                line.SetMapper(mapper)
                line.GetProperty().SetColor(*QColor(LINE).getRgbF()[:3])
                line.GetProperty().SetLineWidth(2 * ratio)
                line.GetProperty().SetLighting(False)
                line.SetPickable(False)
                self._actors.append(line)
            marks = vtk.vtkPolyData()  # a dot at each end
            marks.SetPoints(spots)
            corners = vtk.vtkCellArray()
            for i in range(len(points)):
                corners.InsertNextCell(1, [i])
            marks.SetVerts(corners)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(marks)
            dots = vtk.vtkActor()
            dots.SetMapper(mapper)
            dots.GetProperty().SetColor(*QColor(LINE).getRgbF()[:3])
            dots.GetProperty().SetPointSize(9 * ratio)
            dots.GetProperty().SetRenderPointsAsSpheres(True)
            dots.GetProperty().SetLighting(False)
            dots.SetPickable(False)
            self._actors.append(dots)
            for actor in self._actors:
                top.AddActor(actor)
        view.plotter.render()
