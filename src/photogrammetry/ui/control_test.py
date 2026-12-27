"""Test Control: which control points agree with the rest, and which to check."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from photogrammetry.core.log import DONE, ERROR, INFO, explain
from photogrammetry.pipeline import align

from .state import AppState
from . import theme
from .widgets import button
from .workers import Cancelled, run_task

CHECK_FILL = "#fdefc6"
TITLE = "Test Control"


def run(state: AppState, parent: QWidget) -> list | None:
    """Test the control with a progress window. None if it failed or was cancelled."""
    if state.processing:
        QMessageBox.information(parent, TITLE, "Wait for processing to finish first.")
        return None
    folder = align.work_folder(state.path)
    state.add_log(INFO, "Test Control started.", opens=TITLE)
    failed = []

    def work(progress):
        try:
            return align.control_test(state.project, folder, progress)
        except Exception as exc:
            failed.append(exc)
            raise

    rows = run_task(parent, "Testing Control", work, cancellable=True)
    if rows is not None:
        state.add_log(DONE, "Test Control finished. " + summary(rows), closes=TITLE)
    elif failed and not isinstance(failed[0], Cancelled):
        state.add_log(ERROR, explain(TITLE, failed[0]), closes=TITLE)
        QMessageBox.warning(parent, TITLE, str(failed[0]))
    else:
        state.add_log(INFO, "Test Control was cancelled.", closes=TITLE)
    return rows


def _worst_first(rows) -> list:
    def size(r):
        return max(r.across or 0.0, abs(r.height or 0.0))

    return sorted(rows, key=lambda r: (not (r.position_off or r.height_off), not _tested(r),
                                       -size(r)))


def _tested(r) -> bool:
    return r.across is not None or r.height is not None


def summary(rows) -> str:
    odd = [r.name for r in _worst_first(rows) if r.position_off or r.height_off]
    tested = sum(map(_tested, rows))
    if not odd:
        return f"All {tested} tested points agree."
    agree = tested - len(odd)
    return f"{agree} point{'' if agree == 1 else 's'} agree. Check {', '.join(odd)}."


class ControlTestWindow(QDialog):
    """The result. `action` says which button closed it: "marks", "off", "position", "height" or None."""

    def __init__(self, rows: list, unit: str, parent=None):
        super().__init__(parent, objectName="sheet")
        self.rows = _worst_first(rows)
        self.action = None
        self.setWindowTitle(TITLE)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(QLabel(TITLE, objectName="banner"))
        column = QVBoxLayout()
        column.setContentsMargins(18, 12, 18, 14)
        column.setSpacing(10)
        outer.addLayout(column)

        def note(text: str, style: str = f"color: {theme.MUTED};") -> QLabel:
            label = QLabel(text)
            label.setWordWrap(True)
            label.setStyleSheet(style)
            column.addWidget(label)
            return label

        note("Each control point is left out in turn. The miss is how far the other points "
             "put it from its survey value.")
        self.odd = [r for r in self.rows if r.position_off or r.height_off]
        note(summary(rows), f"background: {theme.tone(CHECK_FILL) if self.odd else theme.TINT}; color: {theme.INK}; "
                            "padding: 8px 12px; border-radius: 8px; font-weight: 600;")

        table = self.table = QTableWidget(len(self.rows), 5)
        table.setHorizontalHeaderLabels(["Point", f"Miss Across ({unit})", f"Miss Height ({unit})",
                                         "Verdict", "What's Off"])
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(32)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row, r in enumerate(self.rows):
            off = r.position_off or r.height_off
            what = ("Position and Height" if r.position_off and r.height_off else
                    "Position" if r.position_off else "Height" if r.height_off else "")
            if not _tested(r):
                values = (r.name, "–", "–", "Not Tested", "Needs 2 marks")
            else:
                values = (r.name, "–" if r.across is None else f"{r.across:.3f}",
                          "–" if r.height is None else f"{r.height:+.3f}",
                          "Check" if off else "Good", what)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 3 and _tested(r):
                    item.setBackground(QColor(theme.tone(CHECK_FILL) if off else theme.TINT))
                table.setItem(row, col, item)
        column.addWidget(table, 1)

        note("Check points are never used by this test. Nothing changes until you press a "
             "button.")
        foot = QHBoxLayout()
        column.addLayout(foot)
        marks = button("Show Marks", lambda: self._done("marks"))
        marks.setToolTip("Go to the selected point on the Control Points page")
        foot.addWidget(marks)
        foot.addStretch(1)
        self.off_button = None
        if self.odd:
            worst = self.odd[0].name
            self.off_button = button(f"Turn Off {worst} and Re-optimize",
                                     lambda: self._done("off"), primary=True)
            foot.addWidget(self.off_button)
            first = self.odd[0]
            # One half is wrong and the other is good: keep the good one.
            keep = (None if first.use != "both" or first.position_off == first.height_off else
                    "position" if first.height_off and first.across is not None else
                    "height" if first.position_off and first.height is not None else None)
            if keep:
                half = self.half_button = button(f"Use {keep.title()} Only",
                                                 lambda: self._done(keep))
                half.setToolTip(f"{worst} keeps holding its {keep}; the other half is ignored. "
                                "Then re-optimizes.")
                foot.addWidget(half)
        foot.addWidget(button("Close", self.reject))
        for b in self.findChildren(type(marks)):
            b.setAutoDefault(False)
        self.resize(780, min(660, 250 + 32 * len(self.rows)))

    def point(self) -> str | None:
        """The point the pressed button is about."""
        if self.action in ("off", "position", "height"):
            return self.odd[0].name
        row = self.table.currentRow()
        if row >= 0:
            return self.rows[row].name
        return self.odd[0].name if self.odd else None

    def _done(self, action: str) -> None:
        self.action = action
        self.accept()
