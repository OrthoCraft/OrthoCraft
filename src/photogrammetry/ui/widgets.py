"""Cards, sidebar navigation and chip rows."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QAbstractButton, QButtonGroup, QFrame, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from . import theme

SHADOW = 4  # px around a card reserved for its shadow


class Card(QWidget):
    """White rounded panel with a soft shadow and an optional centred title.

    The shadow is painted here rather than with a graphics effect, which would
    break the 3D view's native window.
    """

    def __init__(self, title: str | None = None):
        super().__init__()
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(SHADOW + 12, SHADOW + 10, SHADOW + 12, SHADOW + 12)
        self.body.setSpacing(8)
        if title:
            self.body.addWidget(heading(title), 0, Qt.AlignmentFlag.AlignHCenter)
            self.body.addWidget(rule())

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(SHADOW, SHADOW, -SHADOW, -SHADOW)
        qp.setPen(Qt.PenStyle.NoPen)
        shadow = QColor(theme.RAIL)  # dark in every theme
        shadow.setAlpha(9)
        qp.setBrush(shadow)
        for spread in range(SHADOW, 0, -1):
            qp.drawRoundedRect(rect.adjusted(-spread, -spread + 1, spread, spread + 1),
                               12 + spread, 12 + spread)
        qp.setBrush(QColor(theme.CARD))
        qp.setPen(QPen(QColor(theme.BORDER), 1))
        qp.drawRoundedRect(rect, 12, 12)


def heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("heading", True)
    return label


def muted(text: str = "") -> QLabel:
    label = QLabel(text, wordWrap=True)
    label.setProperty("muted", True)
    return label


def rule() -> QFrame:
    line = QFrame()
    line.setProperty("rule", True)
    line.setFixedHeight(1)
    return line


def button(text: str, slot, *, primary: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.setProperty("primary", primary)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.clicked.connect(lambda _=False: slot())
    return b


def chip(text: str) -> QPushButton:
    b = QPushButton(text)
    b.setProperty("chip", True)
    b.setCheckable(True)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


class ChipRow(QWidget):
    """A row of exclusive chips, used where a drop-down would hide the choices."""

    currentIndexChanged = Signal(int)
    picked = Signal(int)  # by the user, not by code

    def __init__(self, items: tuple[tuple[str, str], ...]):
        super().__init__()
        self._items = items
        self._index = 0
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._group = QButtonGroup(self)
        for i, (title, _) in enumerate(items):
            b = chip(title)
            b.setChecked(i == 0)
            self._group.addButton(b, i)
            row.addWidget(b)
        self._group.idClicked.connect(self.setCurrentIndex)
        self._group.idClicked.connect(self.picked)

    def setCurrentIndex(self, index: int) -> None:
        self._group.button(index).setChecked(True)
        if index != self._index:
            self._index = index
            self.currentIndexChanged.emit(index)

    def currentData(self) -> str:
        return self._items[self._index][1]

    def set_empty(self, index: int, empty: bool) -> None:
        """Grey a choice with nothing behind it yet. It can still be picked."""
        b = self._group.button(index)
        if bool(b.property("empty")) != empty:
            b.setProperty("empty", empty)
            b.style().unpolish(b)
            b.style().polish(b)

    def currentText(self) -> str:
        return self._items[self._index][0]

    def setCurrentText(self, text: str) -> None:
        self.setCurrentIndex(next(i for i, (title, _) in enumerate(self._items) if title == text))

    def findData(self, data: str) -> int:
        return next((i for i, (_, key) in enumerate(self._items) if key == data), -1)


class NavItem(QAbstractButton):
    """Sidebar entry with an optional count on the right."""

    def __init__(self, title: str):
        super().__init__()
        self.setText(title)
        self.count: int | None = None
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(44)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def set_count(self, count: int | None) -> None:
        self.count = count
        self.update()

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        selected = self.isChecked() and self.isEnabled()
        qp.setPen(QPen(QColor(theme.HEADER), 1) if self.hasFocus() else Qt.PenStyle.NoPen)
        if selected:
            qp.setBrush(QColor(theme.HEADER))
        elif self.underMouse():
            qp.setBrush(QColor(255, 255, 255, 28))
        else:
            qp.setBrush(Qt.BrushStyle.NoBrush)
        qp.drawRoundedRect(rect, 10, 10)
        font = QFont(self.font())
        font.setPointSizeF(10.5)
        font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Normal)
        qp.setFont(font)
        qp.setPen(QColor(theme.HEADER_INK) if selected else
                  QColor(255, 255, 255, 255 if self.isEnabled() else 80))
        inner = rect.adjusted(18, 0, -14, 0)
        middle = Qt.AlignmentFlag.AlignVCenter
        qp.drawText(inner, middle | Qt.AlignmentFlag.AlignLeft, self.text())
        if self.count is not None:
            qp.drawText(inner, middle | Qt.AlignmentFlag.AlignRight, str(self.count))


class SideNav(QWidget):
    currentRowChanged = Signal(int)

    def __init__(self, titles):
        super().__init__()
        self._row = -1
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        self.items = [NavItem(t) for t in titles]
        self._group = QButtonGroup(self)
        for i, item in enumerate(self.items):
            self._group.addButton(item, i)
            column.addWidget(item)
        self._group.idClicked.connect(self.setCurrentRow)

    def insert_below(self, index: int, widget: QWidget) -> None:
        self.layout().insertWidget(index + 1, widget)

    def currentRow(self) -> int:
        return self._row

    def setCurrentRow(self, index: int) -> None:
        self.items[index].setChecked(True)
        if index != self._row:
            self._row = index
            self.currentRowChanged.emit(index)


class SubNav(QWidget):
    """Indented entries under a sidebar item. Clicking the chosen one closes it."""

    chosen = Signal(object)  # the entry's key, or None

    def __init__(self, items):
        super().__init__()
        column = QVBoxLayout(self)
        column.setContentsMargins(14, 0, 0, 4)
        column.setSpacing(1)
        self.buttons = {}
        for key, title in items:
            b = QPushButton(title.replace(" & ", "\n& ").replace("&", "&&"), objectName="sub")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda on, k=key: self._pick(k if on else None))
            column.addWidget(b)
            self.buttons[key] = b

    def _pick(self, key) -> None:
        self.light(key)
        self.chosen.emit(key)

    def light(self, key) -> None:
        for k, b in self.buttons.items():
            b.setChecked(k == key)


class OnOff(ChipRow):
    """Off and On side by side, for a setting beside its label."""

    toggled = Signal(bool)

    def __init__(self):
        super().__init__((("Off", "off"), ("On", "on")))
        self.setObjectName("segment")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.layout().setContentsMargins(3, 3, 3, 3)
        self.layout().setSpacing(2)
        self.setFixedWidth(104)
        for b in self._group.buttons():
            b.setAutoDefault(False)  # Enter in a dialog mustn't press it
        self.currentIndexChanged.connect(lambda i: self.toggled.emit(i == 1))

    def isChecked(self) -> bool:
        return self._index == 1

    def setChecked(self, on: bool) -> None:
        self.setCurrentIndex(int(on))

    def flip_on_any_click(self) -> None:
        """A click anywhere on the pair turns it the other way."""
        self._group.idClicked.disconnect()
        self._group.idClicked.connect(lambda _: self.setChecked(not self.isChecked()))

    def click(self) -> None:
        """Change to the other choice."""
        if self.isEnabled():
            self.setChecked(not self.isChecked())


def scroll_below_header(table) -> None:
    """Keep a table's vertical scroll track out of its heading row.

    A piece of heading sits above the scroll bar and follows the header's height.
    """
    table.addScrollBarWidget(_HeaderCap(table.horizontalHeader()), Qt.AlignmentFlag.AlignTop)


class _HeaderCap(QFrame):
    def __init__(self, header):
        super().__init__(objectName="headercap")
        self._header = header
        header.installEventFilter(self)
        self.setFixedHeight(header.sizeHint().height())

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.setFixedHeight(self._header.height())
        return False
