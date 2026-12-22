"""A large view of one photo, laid over the window.

It grows out of whatever was double-clicked and shrinks back on closing.
Wheel to zoom, drag to pan. Esc or a click outside the picture closes it.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QRect, QSize, Qt,
                            QVariantAnimation)
from PySide6.QtGui import QColor, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QFrame, QGraphicsScene, QGraphicsView, QLabel,
                               QWidget)

SHARE = 0.86  # of the window, so that there is somewhere outside to click
DURATION = 240  # ms


class PhotoViewer(QWidget):
    def __init__(self, window: QWidget, path: str, origin: QRect | None = None):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        QImageReader.setAllocationLimit(1024)  # MB; large aerial cameras exceed the default
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._image = QPixmap.fromImageReader(QImageReader(path))
        finally:
            QApplication.restoreOverrideCursor()

        self.view = _Zoomable(self._image, self)
        self.view.hide()
        text = Path(path).name if not self._image.isNull() else f"Can't open {path}"
        self.caption = QLabel(f"{text}    Wheel to zoom, drag to pan, Esc to close", self)
        self.caption.setStyleSheet("color: white;")
        self.caption.hide()
        window.installEventFilter(self)
        self._target = QRect()
        self._still = QPixmap()  # a screen-sized copy, cheap to draw while moving
        self._t = 0.0  # 0 at the origin, 1 full size
        self._layout()
        if origin is None:
            origin = QRect(0, 0, self.width() // 10, self.height() // 10)
            origin.moveCenter(self.rect().center())
        self._origin = origin

        self.animation = QVariantAnimation(self)
        self.animation.setDuration(DURATION)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.animation.valueChanged.connect(self._step)
        self.animation.finished.connect(self._arrived)
        self.show()
        self.raise_()
        self.setFocus()
        self.animation.start()

    def dismiss(self) -> None:
        """Shrink back to where it came from, then close."""
        self.view.hide()
        self.caption.hide()
        self.animation.setDirection(QAbstractAnimation.Direction.Backward)
        if self.animation.state() != QAbstractAnimation.State.Running:
            self.animation.start()

    def _step(self, value) -> None:
        self._t = float(value)
        self.update()

    def _arrived(self) -> None:
        if self.animation.direction() == QAbstractAnimation.Direction.Backward:
            self.close()
        else:
            self._t = 1.0
            self.view.show()
            self.caption.show()
            self.view.fit()

    def _layout(self) -> None:
        self.setGeometry(self.parentWidget().rect())
        room = QSize(int(self.width() * SHARE), int(self.height() * SHARE))
        size = room if self._image.isNull() else self._image.size().scaled(
            room, Qt.AspectRatioMode.KeepAspectRatio)
        self._target = QRect((self.width() - size.width()) // 2,
                             (self.height() - size.height()) // 2,
                             size.width(), size.height())
        if not self._image.isNull():
            self._still = self._image.scaled(size * self.devicePixelRatioF(),
                                             Qt.AspectRatioMode.IgnoreAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation)
        self.view.setGeometry(self._target)
        self.caption.adjustSize()
        self.caption.move(self._target.x(), max(self._target.y() - self.caption.height() - 6, 0))

    def eventFilter(self, obj, event):
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._layout()
        return False

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.fillRect(self.rect(), QColor(10, 30, 18, int(190 * self._t)))
        if not self.view.isVisible() and not self._still.isNull():
            a, b, t = self._origin, self._target, self._t
            rect = QRect(*(round(x + (y - x) * t) for x, y in (
                (a.x(), b.x()), (a.y(), b.y()), (a.width(), b.width()),
                (a.height(), b.height()))))
            qp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            qp.drawPixmap(rect, self._still)

    def mousePressEvent(self, event):
        if not self._target.contains(event.position().toPoint()):
            self.dismiss()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.dismiss()


class _Zoomable(QGraphicsView):
    def __init__(self, image: QPixmap, parent: QWidget):
        scene = QGraphicsScene()
        super().__init__(scene, parent)
        scene.setParent(self)
        item = scene.addPixmap(image)
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._zoom = 1.0  # relative to the whole picture fitting the view
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

    def fit(self) -> None:
        self._zoom = 1.0
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def wheelEvent(self, event):
        step = 1.0015 ** event.angleDelta().y()
        zoom = min(max(self._zoom * step, 1.0), 40.0)
        self.scale(zoom / self._zoom, zoom / self._zoom)
        self._zoom = zoom
        event.accept()
