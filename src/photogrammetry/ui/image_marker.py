"""Zoomable photo on which a ground point's pixel position is marked."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImageReader, QPainter, QPen
from PySide6.QtWidgets import QWidget

from . import theme


class ImageMarker(QWidget):
    marked = Signal(float, float)  # full-resolution pixel coordinates
    cleared = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(240, 200)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("Click to mark the point, drag to pan, scroll to zoom, "
                        "right-click to clear the mark")
        self.mark: list[float] | None = None
        self._image = None
        self._zoom = 1.0
        self._offset = QPointF()
        self._press = self._last = None
        self._dragging = False

    def show_image(self, path: str | None, mark=None, focus: QPointF | None = None) -> None:
        self.mark = mark
        self._image = None
        if path:
            image = QImageReader(path).read()
            if not image.isNull():
                self._image = image
        self.fit()
        if mark and self._image is not None:  # zoom in on an existing mark
            self._zoom = max(self._zoom, 2.0)
            self._offset = QPointF(self.width() / 2, self.height() / 2) - QPointF(*mark) * self._zoom

    def fit(self) -> None:
        if self._image is not None:
            self._zoom = min(self.width() / self._image.width(), self.height() / self._image.height())
            self._offset = QPointF((self.width() - self._image.width() * self._zoom) / 2,
                                   (self.height() - self._image.height() * self._zoom) / 2)
        self.update()

    def resizeEvent(self, event):
        self.fit()

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.fillRect(self.rect(), QColor(theme.VIEWPORT))
        if self._image is None:
            qp.setPen(QColor(theme.MUTED))
            qp.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                        "Select a ground point and a photo")
            return
        qp.drawImage(QRectF(self._offset, self._image.size().toSizeF() * self._zoom), self._image)
        if self.mark:
            c = self._offset + QPointF(*self.mark) * self._zoom
            qp.setRenderHint(QPainter.RenderHint.Antialiasing)
            for color, width in ((QColor("black"), 4), (QColor("#ffd400"), 2)):
                qp.setPen(QPen(color, width))
                for d in (QPointF(1, 0), QPointF(0, 1), QPointF(-1, 0), QPointF(0, -1)):
                    qp.drawLine(c + d * 4, c + d * 14)

    def wheelEvent(self, event):
        if self._image is None:
            return
        pos = event.position()
        zoom = min(max(self._zoom * 1.0015 ** event.angleDelta().y(), 0.02), 32)
        self._offset = pos - (pos - self._offset) * (zoom / self._zoom)
        self._zoom = zoom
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
                self.marked.emit(p.x(), p.y())
        self.update()
