"""Recently used projects: the stored list and the card on the start screen."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, Signal

from . import new_project_dialog
from .widgets import Card, button

KEY = "projects/recent"
LIMIT = 6


def load() -> list[Path]:
    """Newest first, leaving out projects that are no longer there."""
    try:
        stored = json.loads(new_project_dialog.settings().value(KEY, "[]", str))
        paths = [Path(p) for p in stored]
    except (ValueError, TypeError):
        return []
    return [p for p in paths if p.is_file()]


def add(path: str | Path) -> None:
    path = Path(path).resolve()
    paths = [path] + [p for p in load() if p.resolve() != path]
    new_project_dialog.settings().setValue(KEY, json.dumps([str(p) for p in paths[:LIMIT]]))


class RecentCard(Card):
    chosen = Signal(str)

    def __init__(self, parent=None):
        super().__init__("Recent Projects")
        self.setParent(parent)
        self.setFixedWidth(520)
        self._buttons = []

    def refresh(self) -> int:
        for b in self._buttons:
            self.body.removeWidget(b)
            b.hide()
            b.deleteLater()
        self._buttons = []
        for path in load():
            label = f"{path.stem}    ·    {path.parent}"
            b = button("", lambda p=str(path): self.chosen.emit(p))
            width = self.width() - 70
            b.setText(b.fontMetrics().elidedText(label, Qt.TextElideMode.ElideMiddle, width)
                      .replace("&", "&&"))
            b.setToolTip(str(path))
            self.body.addWidget(b)
            self._buttons.append(b)
        self.adjustSize()
        return len(self._buttons)
