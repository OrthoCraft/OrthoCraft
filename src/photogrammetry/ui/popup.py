"""Card pop-ups over a dimmed window, and the little shake that draws the eye."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QDialog, QGraphicsDropShadowEffect, QWidget

SHAKE = (0, -10, 10, -8, 8, -5, 5, -2, 2, 0)


def shake(widget: QWidget) -> None:
    """Move a widget quickly from side to side and put it back."""
    running = getattr(widget, "_shaking", None)
    if running is not None and running.state() == QVariantAnimation.State.Running:
        return
    home = widget.pos()
    animation = QVariantAnimation(widget, duration=320)
    animation.setStartValue(0.0)
    animation.setEndValue(float(len(SHAKE) - 1))

    def step(value):
        i = min(int(value), len(SHAKE) - 2)
        offset = SHAKE[i] + (SHAKE[i + 1] - SHAKE[i]) * (value - i)
        widget.move(home + QPoint(round(offset), 0))

    animation.valueChanged.connect(step)
    animation.finished.connect(lambda: widget.move(home))
    widget._shaking = animation
    animation.start()


class Overlay(QDialog):
    """A card with a strong shadow in the middle of the window, which dims behind it.

    The dialog covers the whole window, so clicks outside the card arrive here.
    """

    def __init__(self, parent: QWidget, card: QWidget):
        super().__init__(parent)
        self.setObjectName("task")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.card = card
        card.setParent(self)
        shadow = QGraphicsDropShadowEffect(card, blurRadius=48)
        shadow.setOffset(0, 10)
        shadow.setColor(QColor(10, 40, 20, 150))
        card.setGraphicsEffect(shadow)
        self._owner = parent.window()
        self._owner.installEventFilter(self)
        self._cover()

    def _cover(self) -> None:
        owner = self._owner
        self.setGeometry(owner.geometry())
        self._centre()

    def _centre(self) -> None:
        self.card.adjustSize()
        self.card.move((self.width() - self.card.width()) // 2,
                       (self.height() - self.card.height()) // 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._centre()

    def eventFilter(self, obj, event):
        if obj is self._owner and event.type() in (QEvent.Type.Move, QEvent.Type.Resize):
            self._cover()
        return False

    def paintEvent(self, event):
        QPainter(self).fillRect(self.rect(), QColor(16, 36, 22, 90))

    def mousePressEvent(self, event):
        if not self.card.geometry().contains(event.position().toPoint()):
            shake(self.card)

    def done(self, result: int) -> None:
        self._owner.removeEventFilter(self)
        super().done(result)
