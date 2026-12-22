"""Processing workflow. Stages without an implementation are shown but disabled."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from photogrammetry.pipeline import STAGES, Stage

from . import theme
from .state import AppState
from .widgets import Card, button, muted
from .workers import run_task


class Step(QWidget):
    """Numbered circle joined to its neighbours by a line."""

    def __init__(self, number: int, last: bool):
        super().__init__()
        self.number, self.last = number, last
        self.setFixedWidth(30)
        self.setMinimumHeight(62)

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = self.width() / 2
        if not self.last:
            qp.setPen(QPen(QColor(theme.BORDER), 2))
            qp.drawLine(QPointF(x, 28), QPointF(x, self.height()))
        if self.number > 1:
            qp.drawLine(QPointF(x, 0), QPointF(x, 4))
        qp.setPen(QPen(QColor(theme.STRONG), 1.8))
        qp.setBrush(QColor(theme.CARD))
        qp.drawEllipse(QPointF(x, 16), 11.5, 11.5)
        qp.setPen(QColor(theme.STRONG))
        qp.drawText(self.rect().adjusted(0, 0, 0, 32 - self.height()),
                    Qt.AlignmentFlag.AlignCenter, str(self.number))


class ProcessPage(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        workflow = Card("Workflow")
        workflow.setMaximumWidth(760)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(0)
        self.buttons = []
        for row, stage in enumerate(STAGES):
            grid.addWidget(Step(row + 1, row == len(STAGES) - 1), row, 0)
            text = QVBoxLayout()
            text.setContentsMargins(0, 6, 0, 0)
            text.setSpacing(2)
            text.addWidget(QLabel(f"<b>{stage.title}</b>"))
            text.addWidget(muted(stage.detail))
            text.addStretch(1)
            grid.addLayout(text, row, 1)
            run = button("Run" if stage.run else "Not built yet",
                         lambda s=stage: self._run(s), primary=stage.run is not None)
            grid.addWidget(run, row, 2, Qt.AlignmentFlag.AlignTop)
            self.buttons.append((stage, run))
        workflow.body.addLayout(grid)
        workflow.body.addStretch(1)

        summary = Card("Project")
        summary.setFixedWidth(300)
        self.facts = {}
        for key in ("Photos in use", "With GPS", "Control points", "Check points",
                    "Coordinate system"):
            summary.body.addWidget(muted(key))
            value = QLabel(wordWrap=True)
            value.setStyleSheet(f"font-size: 15pt; color: {theme.STRONG};"
                                if key != "Coordinate system" else "font-weight: 600;")
            summary.body.addWidget(value)
            self.facts[key] = value
        summary.body.addStretch(1)

        outer.addStretch(1)
        outer.addWidget(workflow, 10)
        outer.addWidget(summary)
        outer.addStretch(1)

        for signal in (state.project_replaced, state.photos_changed, state.points_changed,
                       state.crs_changed):
            signal.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        p = self.state.project
        used = [x for x in p.photos if x.enabled]
        for key, value in (("Photos in use", len(used)),
                           ("With GPS", sum(x.geolocated for x in used)),
                           ("Control points", sum(x.role == "control" for x in p.points)),
                           ("Check points", sum(x.role == "check" for x in p.points)),
                           ("Coordinate system", p.crs.name)):
            self.facts[key].setText(str(value))
        for stage, run in self.buttons:
            run.setEnabled(stage.run is not None and len(used) >= 3)

    def _run(self, stage: Stage) -> None:
        result = run_task(self, stage.title, lambda progress: stage.run(self.state.project, progress))
        if result is not None:
            self.state.project.products, self.state.project.results = result
            self.state.touch(self.state.products_changed)
