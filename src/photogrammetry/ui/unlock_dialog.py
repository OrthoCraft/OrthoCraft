"""The red card asking before the calibration settings are unlocked."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .popup import Overlay


class UnlockDialog(Overlay):
    """Cancel, or Unlock Calibration and then confirm it."""

    def __init__(self, parent: QWidget):
        card = QFrame(objectName="unlock")
        card.setFixedWidth(478)
        super().__init__(parent, card)
        column = QVBoxLayout(card)
        column.setContentsMargins(2, 2, 2, 16)
        column.addWidget(QLabel("\u26a0  Unlock Calibration?", objectName="unlockTitle"))
        text = QLabel("<p><b>The orthomosaic will be marked Not Current.</b><br>It stays in the "
                      "project and you can still open it. After you recalibrate, run the "
                      "orthomosaic again to update it.</p>", wordWrap=True)
        text.setContentsMargins(18, 4, 18, 4)
        text.setFixedWidth(470)
        column.addWidget(text)
        row = QHBoxLayout()
        row.setContentsMargins(18, 0, 18, 0)
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        self.unlock = QPushButton("\U0001f513 Unlock Calibration", objectName="red")
        self.unlock.clicked.connect(self._press)
        row.addWidget(self.unlock)
        for widget in (cancel, self.unlock):
            widget.setCursor(Qt.CursorShape.PointingHandCursor)
            widget.setAutoDefault(False)
        column.addLayout(row)
        self._asked = False

    def _press(self) -> None:
        if self._asked:
            self.accept()
            return
        self._asked = True
        self.unlock.setMinimumWidth(self.unlock.width())  # so it doesn't jump
        self.unlock.setText("Confirm?")
