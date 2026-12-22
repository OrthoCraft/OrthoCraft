"""A large view of one photo, laid over the window.

It grows out of whatever was double-clicked and shrinks back on closing.
Wheel to zoom, drag to pan, arrow keys for the next photo. Esc or a click
outside the picture closes it.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QObject, QRect, QRunnable,
                            QSize, Qt, QThreadPool, QVariantAnimation, Signal)
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import QFrame, QGraphicsScene, QGraphicsView, QLabel, QWidget

SHARE = 0.86  # of the window, so that there is somewhere outside to click
DURATION = 240  # ms


class _Loaded(QObject):
    done = Signal(str, QImage)


class _Load(QRunnable):
    def __init__(self, path: str):
        super().__init__()
        self.path, self.signals = path, _Loaded()

    def run(self):
        image = QImageReader(self.path).read()
        try:
            self.signals.done.emit(self.path, image)
        except RuntimeError:
            pass  # the application is closing


class PhotoViewer(QWidget):
    step = Signal(int)  # the user asked for the next (+1) or previous (-1) photo

    def __init__(self, window: QWidget, path: str, origin: QRect | None = None,
                 placeholder: QPixmap | None = None):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        QImageReader.setAllocationLimit(1024)  # MB; large aerial cameras exceed the default
        self._placeholder = placeholder or QPixmap()
        self._arrived_open = False
        self._set_source(path, "")

        self.view = _Zoomable(self)
        self.view.hide()
        self.caption = QLabel(self)
        self.caption.setStyleSheet("color: white;")
        self.caption.hide()
        self._say("Loading full resolution…")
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

        self._read()

    def show_photo(self, path: str, origin: QRect | None = None, note: str = "") -> None:
        """Change to another photo; the old one stays up until the new one is read."""
        self._set_source(path, note)
        self._placeholder = QPixmap()
        if origin is not None:
            self._origin = origin
        self._say("Loading full resolution…")
        self._layout()
        self._read()

    def set_note(self, note: str) -> None:
        self._note = note

    def _set_source(self, path: str, note: str) -> None:
        self._path, self._note = path, note
        self._name = Path(path).name
        self._size = QImageReader(path).size()  # from the header only, so it is quick
        self._image = QPixmap()

    def _say(self, text: str) -> None:
        note = f"    [{self._note}]" if self._note else ""
        self.caption.setText(f"{self._name}{note}    {text}")
        self.caption.adjustSize()

    def _read(self) -> None:
        self._job = _Load(self._path)
        self._job.signals.done.connect(self._loaded)
        QThreadPool.globalInstance().start(self._job)

    def _loaded(self, path: str, image: QImage) -> None:
        if path != self._path:
            return  # the user has already moved on
        if image.isNull():
            self._say("Can't open this file")
            self.view.set_image(QPixmap())
            return
        self._image = QPixmap.fromImage(image)
        self.view.set_image(self._image)
        self._say("Wheel to zoom, drag to pan, ← → for more, Esc to close")
        self._layout()
        if self._arrived_open:
            self.view.show()
            self.view.fit()
        self.update()

    def dismiss(self) -> None:
        """Shrink back to where it came from, then close."""
        self._arrived_open = False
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
            self._arrived_open = True
            self.caption.show()
            if not self._image.isNull():
                self.view.show()
                self.view.fit()
            self.update()

    def _layout(self) -> None:
        self.setGeometry(self.parentWidget().rect())
        room = QSize(int(self.width() * SHARE), int(self.height() * SHARE))
        size = self._size.scaled(room, Qt.AspectRatioMode.KeepAspectRatio) if (
            self._size.isValid()) else room
        self._target = QRect((self.width() - size.width()) // 2,
                             (self.height() - size.height()) // 2,
                             size.width(), size.height())
        source = self._placeholder if self._image.isNull() else self._image
        if not source.isNull():
            self._still = source.scaled(size * self.devicePixelRatioF(),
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
        if not self.view.isVisible():
            a, b, t = self._origin, self._target, self._t
            rect = QRect(*(round(x + (y - x) * t) for x, y in (
                (a.x(), b.x()), (a.y(), b.y()), (a.width(), b.width()),
                (a.height(), b.height()))))
            qp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            if self._still.isNull():
                qp.fillRect(rect, QColor(40, 60, 48))
            else:
                qp.drawPixmap(rect, self._still)

    def mousePressEvent(self, event):
        if not self._target.contains(event.position().toPoint()):
            self.dismiss()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.dismiss()
        elif key in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.step.emit(1)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.step.emit(-1)


class _Zoomable(QGraphicsView):
    def __init__(self, parent: QWidget):
        scene = QGraphicsScene()
        super().__init__(scene, parent)
        scene.setParent(self)
        self._item = item = scene.addPixmap(QPixmap())
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._zoom = 1.0  # relative to the whole picture fitting the view
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

    def set_image(self, image: QPixmap) -> None:
        self._item.setPixmap(image)
        self.setSceneRect(self._item.boundingRect())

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
