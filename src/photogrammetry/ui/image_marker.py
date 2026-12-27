"""Zoomable photo on which a ground point's pixel position is marked."""

from __future__ import annotations

from collections import OrderedDict

from PySide6.QtCore import QPointF, QRectF, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPen
from PySide6.QtWidgets import QWidget

from . import theme
from .photo_viewer import _Load
from .point_card import draw_mark

KEPT = 3  # decoded photos held in memory; a 45 MP one is about 180 MB


class ImageMarker(QWidget):
    marked = Signal(float, float)  # full-resolution pixel coordinates
    cleared = Signal()
    step = Signal(int)  # arrow keys: next (+1) or previous (-1) photo
    ready = Signal(str)  # a photo has been read and is showing

    def __init__(self):
        super().__init__()
        self.setMinimumSize(240, 200)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("Click to mark the point, drag to pan, scroll to zoom, "
                        "right-click to clear the mark, arrow keys for the next photo, "
                        "Shift+arrow keys to move the mark one pixel")
        QImageReader.setAllocationLimit(1024)
        self.mark: list[float] | None = None
        self.expected: tuple[float, float] | None = None
        self.auto = False  # the mark was found by auto-mark
        self.compare: list[float] | None = None  # auto-mark's spot beside a hand mark
        self.calculated: list[float] | None = None  # where all the marks put the point
        self._path = self._key = None
        self._image: QImage | None = None
        self._failed = False
        self._cache: OrderedDict[str, QImage] = OrderedDict()
        self._jobs: dict[str, _Load] = {}
        self._zoom = 1.0
        self._offset = QPointF()
        self._moved = False  # the user has zoomed or panned this view
        self._press = self._last = None
        self._dragging = False

    def show_image(self, path: str | None, mark=None, expected=None, key=None,
                   auto: bool = False) -> None:
        """Show a photo, zoomed to the mark or to where the point is expected.

        Asking again for the same photo and key only updates the overlays, so
        the view stays put.
        """
        same = path == self._path and key == self._key
        self.mark, self.expected, self.auto = mark, expected, auto
        if not same:
            self.compare = self.calculated = None
        if same:
            self.update()
            return
        self._path, self._key = path, key
        self._moved = False
        self._failed = False
        self._image = self._cache.get(path) if path else None
        if self._image is not None:
            self._cache.move_to_end(path)
            self.fit()
        elif path:
            self._read(path)
        self.update()

    def set_marks(self, mark, auto: bool, compare, calculated) -> None:
        """Change the marks on the photo being shown, leaving the view where it is."""
        self.mark, self.auto, self.compare, self.calculated = mark, auto, compare, calculated
        self.update()

    def preload(self, path: str) -> None:
        if path not in self._cache:
            self._read(path)

    def _read(self, path: str) -> None:
        if path in self._jobs:
            return
        job = self._jobs[path] = _Load(path)
        job.setAutoDelete(False)
        job.signals.done.connect(self._loaded)
        QThreadPool.globalInstance().start(job)

    def _loaded(self, path: str, image: QImage) -> None:
        self._jobs.pop(path, None)
        if not image.isNull():
            self._cache[path] = image
            while len(self._cache) > KEPT:
                self._cache.popitem(last=False)
        if path != self._path:
            return  # read ahead, or the user has moved on
        self._failed = image.isNull()
        self._image = None if self._failed else image
        self.fit()
        self.ready.emit(path)

    def fit(self) -> None:
        """The whole photo, or close in on the mark or the expected place."""
        if self._image is None:
            return
        w, h = self._image.width(), self._image.height()
        self._zoom = min(self.width() / w, self.height() / h)
        self._offset = QPointF((self.width() - w * self._zoom) / 2,
                               (self.height() - h * self._zoom) / 2)
        target = self.mark or self.expected
        if target and -0.05 * w <= target[0] <= 1.05 * w and -0.05 * h <= target[1] <= 1.05 * h:
            # Wider around a guess than around a mark already made.
            span = 700 if self.mark else 1400
            self._zoom = max(self._zoom, self.width() / span)
            self._offset = QPointF(self.width() / 2, self.height() / 2) - QPointF(*target) * self._zoom
        self.update()

    def resizeEvent(self, event):
        if not self._moved:
            self.fit()

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.fillRect(self.rect(), QColor(theme.VIEWPORT))
        if self._image is None:
            qp.setPen(QColor(theme.INK))
            text = ("Select a ground point and a photo" if not self._path else
                    "Can't open this photo" if self._failed else "Loading photo…")
            qp.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)
            return
        qp.drawImage(QRectF(self._offset, self._image.size().toSizeF() * self._zoom), self._image)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.expected and not self.mark:
            c = self._offset + QPointF(*self.expected) * self._zoom
            for color, width in ((QColor("black"), 4), (QColor("white"), 2)):
                qp.setPen(QPen(color, width, Qt.PenStyle.DashLine))
                qp.drawEllipse(c, 26, 26)
        mine, auto = (None, self.mark) if self.auto else (self.mark, self.compare)
        for kind, value in (("mine", mine), ("auto", auto), ("calculated", self.calculated)):
            if value:
                # Beside your own mark, auto-mark's spot is only for comparison: fainter.
                qp.setOpacity(0.45 if kind == "auto" and not self.auto else 1.0)
                draw_mark(qp, self._offset + QPointF(*value) * self._zoom, kind, 1.25)

    def wheelEvent(self, event):
        if self._image is None:
            return
        pos = event.position()
        zoom = min(max(self._zoom * 1.0015 ** event.angleDelta().y(), 0.02), 32)
        self._offset = pos - (pos - self._offset) * (zoom / self._zoom)
        self._zoom = zoom
        self._moved = True
        self.update()

    def keyPressEvent(self, event):
        key = event.key()
        step = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
                Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}.get(key)
        if step and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._nudge(*step)
        elif key in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.step.emit(1)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.step.emit(-1)
        else:
            super().keyPressEvent(event)

    def _nudge(self, dx: int, dy: int) -> None:
        if not self.mark or self._image is None:
            return
        self.mark = [min(max(self.mark[0] + dx, 0), self._image.width() - 1),
                     min(max(self.mark[1] + dy, 0), self._image.height() - 1)]
        self._moved = True
        self.auto = False
        self.marked.emit(*self.mark)
        self.update()

    def mousePressEvent(self, event):
        self._press = self._last = event.position()
        self._dragging = False

    def mouseMoveEvent(self, event):
        if self._press is None:
            return
        pos = event.position()
        if (pos - self._press).manhattanLength() > 4:
            self._dragging = True
        if self._dragging:
            self._offset += pos - self._last
            self._moved = True
            self.update()
        self._last = pos

    def mouseReleaseEvent(self, event):
        click, self._press = not self._dragging, None
        if not click or self._image is None:
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.mark = None
            self.cleared.emit()
        elif event.button() == Qt.MouseButton.LeftButton:
            p = (event.position() - self._offset) / self._zoom
            if 0 <= p.x() < self._image.width() and 0 <= p.y() < self._image.height():
                self.mark = [p.x(), p.y()]
                self.auto = False
                self._moved = True
                self.marked.emit(p.x(), p.y())
        self.update()
