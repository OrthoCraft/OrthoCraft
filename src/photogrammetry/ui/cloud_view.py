"""How the point cloud is coloured, and which classes of it are drawn: a small panel in the
bottom left corner of the 3D viewer."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QRectF, Qt, Signal
from PySide6.QtGui import QPainterPath, QRegion
from PySide6.QtWidgets import (QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QScrollArea, QVBoxLayout, QWidget)

from photogrammetry.core import classes, model3d

from . import theme
from .widgets import button, chip, heading, rule

CLASSIFICATION, RGB, HEIGHT, INTENSITY = "Classification", "RGB", "Height", "Intensity"
MATCH = "Photo Match"
MODES = (CLASSIFICATION, RGB, HEIGHT, INTENSITY, MATCH)
GOOD, BAD = 0.25, 0.75  # mismatch scores drawn full green and full red
MARGIN = 12
LEAST_ROWS = 60  # pixels of the class list kept in the shortest view
WIDTH = 240  # of the panels over the viewer
# The panel's order: code, short name, colour.
CLASSES = ((classes.GROUND, "Ground", (170, 130, 85)),
           (classes.LOW, "Low Veg.", (150, 200, 110)),
           (classes.MEDIUM, "Medium Veg.", (70, 160, 80)),
           (classes.HIGH, "High Veg.", (35, 110, 60)),
           (classes.BUILDING, "Building", (80, 120, 215)),
           (classes.UNCLASSIFIED, "Unclassified", (235, 90, 70)),
           (classes.NEVER, "Never Classified", (255, 255, 255)),
           (classes.NOISE, "Low Noise", (0, 0, 0)))
OTHER = (150, 150, 150)  # codes this program doesn't make, as a LiDAR file may hold
# Low to high.
RAMP = ((48, 18, 130), (30, 130, 220), (40, 190, 140), (170, 215, 60), (250, 170, 40), (200, 40, 40))


def _ramp() -> np.ndarray:
    at, stops = np.linspace(0, 1, 256), np.linspace(0, 1, len(RAMP))
    return np.column_stack([np.interp(at, stops, [c[k] for c in RAMP])
                            for k in range(3)]).astype(np.uint8)


def height_range(model: model3d.Model) -> tuple[float, float]:
    """The heights the ramp runs between: all but the very lowest and highest points."""
    z = np.asarray(model.data.points)[:, 2]
    low, high = np.percentile(z[:: max(1, len(z) // 200_000)], (2, 98))
    return float(low), float(high)


def colors(model: model3d.Model, mode: str, smooth: bool, keep=slice(None),
           heights: tuple[float, float] | None = None) -> np.ndarray | None:
    """(n, 3) colour of the points picked by keep, or None to draw them grey."""
    if mode == CLASSIFICATION and model.cls is not None:
        table = np.full((256, 3), OTHER, np.uint8)
        for code, _, color in CLASSES:
            table[code] = color
        return table[model.cls[keep]]
    if mode == HEIGHT:
        low, high = heights or height_range(model)
        z = np.asarray(model.data.points)[keep, 2]
        return _ramp()[(np.clip((z - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)]
    if mode == MATCH and model.match is not None:
        return match_colors(model, keep)
    if mode == INTENSITY and model.intensity is not None:
        return np.repeat(model.intensity[keep][:, None], 3, axis=1)
    if not model.rgb:
        return None
    name = model3d.SMOOTH if smooth and model3d.SMOOTH in model.data.point_data else model.rgb
    return np.asarray(model.data.point_data[name])[keep]


def match_colors(model: model3d.Model, keep=slice(None)) -> np.ndarray:
    """Green where the photos agree with the cloud, through yellow to red where they don't;
    grey, shaded as the cloud is, where it can't be judged."""
    score = model.match[keep]
    t = np.clip(((score.astype(np.float32) - 1) / 254 - GOOD) / (BAD - GOOD), 0, 1)
    out = np.empty((len(score), 3), np.uint8)
    out[:, 0] = np.clip(2 * t, 0, 1) * 235
    out[:, 1] = np.clip(2 - 2 * t, 0, 1) * 220
    out[:, 2] = 30
    plain = score == 0
    if model.rgb:
        seen = np.asarray(model.data.point_data[model.rgb])[keep][plain]
        out[plain] = (seen.mean(axis=1, dtype=np.float32) * 0.7).astype(np.uint8)[:, None]
    else:
        out[plain] = 110
    return out


def shown(model: model3d.Model, hidden: set[int], keep=slice(None)) -> np.ndarray | None:
    """Which of the points picked by keep to draw, or None for all of them."""
    if model.cls is None or not hidden:
        return None
    table = np.ones(256, bool)
    table[list(hidden)] = False
    return table[model.cls[keep]]


def hidden_mask(hidden: set[int]) -> int:
    """The classes turned off, one bit for each, as the shader reads them."""
    return sum(1 << code for code in hidden)


# The graphics card leaves out the classes turned off, so a switch takes no time however big
# the cloud. Each point's class travels in the fourth byte of its colour.
SHADER_AT = "//VTK::Color::Impl"
SHADER = SHADER_AT + """
  vec2 across = gl_PointCoord - vec2(0.5);  // round points, not squares
  if (dot(across, across) > 0.25) discard;
  int cls = int(vertexColorVSOutput.a * 255.0 + 0.5) & 31;  // the rest is the width
  if (cls < 31 && ((hiddenClasses >> cls) & 1) != 0) discard;
  opacity = 1.0;
"""

# Each point is as wide on screen as its own distance calls for, so size changes smoothly.
SIZE_AT = "//VTK::PositionVC::Impl"
SIZE_SHADER = SIZE_AT + """
  float wider = exp2(0.5 * float(int(scalarColor.a * 255.0 + 0.5) >> 5));
  gl_PointSize = clamp(pointScale * wider / gl_Position.w, pointLeast, pointMost);
"""
LEAST, MOST = 1.3, 18.0  # pixels, before Windows display scaling


def left_out(mode: str, off: set[int]) -> set[int]:
    """The classes not drawn. The class switches are for the Classification view; the other
    views show the cloud as it is, always without the noise."""
    return set(off) if mode == CLASSIFICATION else {classes.NOISE}


def round_off(panel: QWidget) -> None:
    """Round a panel over the viewer: it is a window of its own, so its corners are cut."""
    path = QPainterPath()
    path.addRoundedRect(QRectF(panel.rect()), 12, 12)
    panel.setMask(QRegion(path.toFillPolygon().toPolygon()))


class CloudPanel(QFrame):
    changed = Signal()  # the colours
    switched = Signal()  # a class turned off or on
    reclassify_asked = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent, objectName="cloudview")
        self.mode, self.hidden_classes = RGB, {classes.NOISE}  # strays, until asked for
        self._alone = None  # (the class shown by itself, what was hidden before)
        self._model = None
        # The viewer paints straight to the screen: only a window of its own shows over it.
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setFixedWidth(WIDTH)

        box = QVBoxLayout(self)
        box.setContentsMargins(12, 8, 12, 10)
        box.setSpacing(5)
        box.addWidget(heading("View"), 0, Qt.AlignmentFlag.AlignHCenter)
        box.addWidget(rule())
        views = QWidget(objectName="segment")
        grid = QGridLayout(views)
        grid.setContentsMargins(3, 3, 3, 3)
        grid.setSpacing(2)
        self.modes, group = {}, QButtonGroup(self)
        for i, mode in enumerate(MODES):
            b = self.modes[mode] = self._button(mode)
            group.addButton(b)
            grid.addWidget(b, i // 2, i % 2, 1, 2 if mode == MATCH else 1)
            b.clicked.connect(lambda _=False, m=mode: self._pick(m))
        box.addWidget(views)
        self.key = QLabel("Green matches the photos, red doesn't.\nGrey can't be judged.")
        self.key.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.key.setStyleSheet("font-size: 8.5pt;")
        self.key.hide()
        box.addWidget(self.key)

        self.list = QWidget()
        outer = QVBoxLayout(self.list)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        outer.addWidget(rule())
        outer.addWidget(heading("Classes"))
        holder = QWidget()
        rows = QGridLayout(holder)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setColumnStretch(1, 1)
        rows.setHorizontalSpacing(6)
        rows.setVerticalSpacing(3)
        self.scroll = QScrollArea()  # the classes scroll when the view is too short for them
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget "
                                  "{ background: transparent; }")
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(holder)
        self._above: QWidget | None = None  # what the card must stay clear of
        outer.addWidget(self.scroll)
        self.switches: dict[int, tuple] = {}
        self._never: tuple = ()  # the row for points no one has classified
        for row, (code, name, color) in enumerate(CLASSES):
            swatch = QLabel()
            swatch.setFixedSize(12, 12)
            swatch.setStyleSheet(f"background: rgb{color}; border-radius: 3px;"
                                 "border: 1px solid rgba(128, 128, 128, 110);")
            label = QLabel(name)
            for w in (swatch, label):
                w.setToolTip(f"{classes.NAMES[code]}: ASPRS class {code}.\n"
                             "Double-click to show only this class, again to go back.")
                w.mouseDoubleClickEvent = lambda _event, c=code: self._solo(c)
            rows.addWidget(swatch, row, 0)
            rows.addWidget(label, row, 1)
            seg = QWidget(objectName="segment")
            line = QHBoxLayout(seg)
            line.setContentsMargins(2, 2, 2, 2)
            line.setSpacing(1)
            pair = QButtonGroup(seg)
            off, on = self._button("Off"), self._button("On")
            for b in (off, on):
                b.setFixedWidth(34)
                pair.addButton(b)
                line.addWidget(b)
                b.clicked.connect(lambda _=False, c=code: self._switch(c))
            (off if code in self.hidden_classes else on).setChecked(True)
            rows.addWidget(seg, row, 2)
            self.switches[code] = (off, on)
            if code == classes.NEVER:
                self._never = (swatch, label, seg)
        self.reclassify = button("Re-Classify", self.reclassify_asked.emit)
        self.reclassify.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reclassify.setToolTip("Sorts all the points into classes again.")
        outer.addWidget(self.reclassify)
        box.addWidget(self.list)
        self.hide()

    def _button(self, text: str):
        b = chip(text)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space belongs to drawing
        return b

    def _pick(self, mode: str) -> None:
        if mode != self.mode:
            self.mode = mode
            self._show_switches()
            self.changed.emit()

    def _show_switches(self) -> None:
        """The class switches belong to the Classification view."""
        model = self._model
        self.key.setVisible(self.mode == MATCH)
        self.list.setVisible(model is not None and model.cls is not None
                             and self.mode == CLASSIFICATION)
        never = (model is not None and model.cls is not None
                 and bool((model.cls == classes.NEVER).any()))
        for w in self._never:
            w.setVisible(never)
        if not self.isHidden():
            self.place()

    def _switch(self, code: int) -> None:
        """A click anywhere on a class's Off/On pair turns it the other way."""
        self._alone = None  # a choice made by hand is the one to keep
        self.hidden_classes ^= {code}
        self._show_pairs()
        self.switched.emit()

    def _solo(self, code: int) -> None:
        """Only this class; a second time, everything as it was before."""
        if self._alone and self._alone[0] == code:
            self.hidden_classes, self._alone = set(self._alone[1]), None
        else:
            before = self._alone[1] if self._alone else set(self.hidden_classes)
            self.hidden_classes, self._alone = set(self.switches) - {code}, (code, before)
        self._show_pairs()
        self.switched.emit()

    def _show_pairs(self) -> None:
        for code, (off, on) in self.switches.items():
            (off if code in self.hidden_classes else on).setChecked(True)

    def hidden(self) -> set[int]:
        """The classes not drawn in the view showing now."""
        return left_out(self.mode, self.hidden_classes)

    def choose(self, mode: str) -> None:
        """Show another view, as if it had been picked."""
        self.modes[mode].setChecked(True)
        self._pick(mode)

    def reset(self) -> None:
        """Another project: colours as measured, every class but noise drawn."""
        self.mode, self.hidden_classes, self._alone = RGB, {classes.NOISE}, None
        self._show_pairs()

    def show_for(self, model: model3d.Model | None) -> None:
        """Offer what this cloud holds; hidden altogether for a mesh or no model."""
        self._model = model
        if model is None or model.tiles is None:
            self.hide()
            return
        has = {CLASSIFICATION: model.cls is not None, RGB: model.rgb is not None, HEIGHT: True,
               INTENSITY: model.intensity is not None, MATCH: model.order is not None}
        why = {CLASSIFICATION: "This cloud hasn't been classified.",
               RGB: "This cloud has no colour.",
               INTENSITY: "Only LiDAR points have intensity; points made from photos don't.",
               MATCH: "Photo Match needs the whole cloud loaded."}
        if self.mode == MATCH and model.match is None:
            self.mode = RGB  # picked again, it is worked out for this cloud
        if not has[self.mode]:
            self.mode = RGB if has[RGB] else HEIGHT
        for mode, b in self.modes.items():
            b.setEnabled(has[mode])
            b.setToolTip("" if has[mode] else why[mode])
            b.setChecked(mode == self.mode)
        self._show_switches()
        self.show()
        self.place()
        self.raise_()

    def keep_below(self, widget: QWidget) -> None:
        self._above = widget

    def place(self) -> None:
        """Keep to the bottom left corner."""
        full = self.scroll.widget().sizeHint().height()
        self.scroll.setFixedHeight(full)
        self.list.layout().activate()
        self.layout().activate()
        if self._above is not None:
            over = (self.sizeHint().height() + MARGIN + 8 + self._above.geometry().bottom()
                    - self.parentWidget().height())
            if over > 0:
                self.scroll.setFixedHeight(max(full - over, LEAST_ROWS))
                self.list.layout().activate()
                self.layout().activate()
        self.resize(self.width(), self.sizeHint().height())
        self.move(MARGIN, max(self.parentWidget().height() - self.height() - MARGIN, 0))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        round_off(self)

    def event(self, event):
        # Clicks and the wheel on the panel must not reach the viewer underneath.
        if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                            QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove,
                            QEvent.Type.Wheel):
            event.accept()
            return True
        return super().event(event)
