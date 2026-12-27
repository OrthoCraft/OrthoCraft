"""One control point: its values, how well the marks agree, and every photo of it."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QBoxLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QScrollArea, QVBoxLayout, QWidget)

from photogrammetry.core.project import ROLE_CHECK, ROLE_CONTROL, GroundPoint
from photogrammetry.pipeline import automark

from . import theme
from . import actions
from .popup import shake
from .state import AppState
from .widgets import Card, button, muted

HALF = 300  # pixels of the photo loaded around the point
THUMB_SPAN, EDITOR_SPAN = 130, 190  # pixels of the photo shown across
CLOSEST, WIDEST = 8, 560  # limits of the large photo's zoom, in photo pixels across
CRISP = 8  # screen pixels per photo pixel from which pixels are shown as squares
WIDE = 520  # from this card width: three small photos across, errors on one line
MINE, CALCULATED, AUTO = "#ffe14d", "#3ddc63", "#4aa3ff"


class _Crops(QThread):
    """Cuts the piece around the point out of each photo, one after another."""

    ready = Signal(str, QImage, int, int)

    def __init__(self, wanted: list, parent=None):
        super().__init__(parent)
        self.wanted = wanted  # (path, x, y)
        self.stop = False

    def run(self):
        for path, x, y in self.wanted:
            if self.stop:
                return
            try:
                with Image.open(path) as photo:
                    left, top = int(x) - HALF, int(y) - HALF
                    piece = photo.crop((left, top, left + 2 * HALF, top + 2 * HALF)).convert("RGB")
            except (OSError, ValueError):
                continue
            image = QImage(piece.tobytes(), piece.width, piece.height, piece.width * 3,
                           QImage.Format.Format_RGB888).copy()
            self.ready.emit(path, image, left, top)


def draw_mark(qp: QPainter, at: QPointF, kind: str, scale: float = 1.0) -> None:
    """Mine: yellow + in a circle. Calculated: green X. Auto: small blue circle."""
    colour = {"mine": MINE, "calculated": CALCULATED, "auto": AUTO}[kind]
    for pen in (QPen(QColor(0, 0, 0, 160), 3.4), QPen(QColor(colour), 1.6)):
        qp.setPen(pen)
        qp.setBrush(Qt.BrushStyle.NoBrush)
        x, y = at.x(), at.y()
        if kind == "mine":
            r = 13 * scale
            qp.drawEllipse(at, r, r)
            qp.drawLine(QPointF(x - r + 3, y), QPointF(x + r - 3, y))
            qp.drawLine(QPointF(x, y - r + 3), QPointF(x, y + r - 3))
        elif kind == "calculated":
            r = 8 * scale
            qp.drawLine(QPointF(x - r, y - r), QPointF(x + r, y + r))
            qp.drawLine(QPointF(x - r, y + r), QPointF(x + r, y - r))
        else:
            qp.drawEllipse(at, 5 * scale, 5 * scale)


class PhotoView(QWidget):
    """A piece of one photo with the point's marks on it."""

    clicked = Signal(object)  # position in the photo, or None for a thumbnail

    def __init__(self, path: str, editable: bool = False):
        super().__init__()
        self.path, self.editable = path, editable
        self.image: QImage | None = None
        self.origin = QPointF(0, 0)
        self.mine = self.auto = self.calculated = None
        self.span = EDITOR_SPAN if editable else THUMB_SPAN
        self.grow = 1.0
        self.setCursor(Qt.CursorShape.CrossCursor if editable else Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(215 if editable else 112)
        self._held: QPointF | None = None  # the middle of the view, once moved by hand
        self._drag: QPointF | None = None

    def set_image(self, image: QImage, left: int, top: int) -> None:
        self.image, self.origin = image, QPointF(left, top)
        self.update()

    def _centre(self) -> QPointF:
        at = self.mine or self.auto or self.calculated
        return QPointF(*at) if at else self.origin + QPointF(HALF, HALF)

    def _view(self) -> tuple[float, QPointF]:
        """Screen pixels per photo pixel, and the photo position at the widget's corner."""
        scale = self.width() / self.span
        centre = self._held if self._held is not None else self._centre()
        return scale, centre - QPointF(self.width(), self.height()) / (2 * scale)

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,
                         self.width() / self.span < CRISP)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 7, 7)
        qp.setClipPath(clip)
        qp.fillRect(self.rect(), QColor("#39423b"))
        if self.image is None:
            qp.setPen(QColor("#c9d8cd"))
            qp.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loading…")
            return
        if self.grow != 1.0:
            middle = QPointF(self.width(), self.height()) / 2
            qp.translate(middle)
            qp.scale(self.grow, self.grow)
            qp.translate(-middle)
        scale, corner = self._view()
        at = lambda p: (QPointF(*p) - corner) * scale
        target = QRectF((self.origin - corner) * scale, (self.origin - corner + QPointF(
            self.image.width(), self.image.height())) * scale)
        qp.drawImage(target, self.image)
        size = 1.25 if self.editable else 0.9
        for kind, value in (("mine", self.mine), ("calculated", self.calculated),
                            ("auto", self.auto)):
            if value:
                draw_mark(qp, at(value), kind, size)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # The photo keeps its shape as the panel is widened.
        height = max(215 if self.editable else 112, round(self.width() * 0.6))
        if self.minimumHeight() != height:
            self.setFixedHeight(height)

    def mousePressEvent(self, event):
        if self.editable and event.button() == Qt.MouseButton.MiddleButton:
            self._drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if not self.editable:
            self.clicked.emit(None)
        elif self.image is not None:
            scale, corner = self._view()
            self._held = corner + QPointF(self.width(), self.height()) / (2 * scale)  # don't jump
            at = corner + event.position() / scale
            self.clicked.emit([at.x(), at.y()])

    def mouseMoveEvent(self, event):
        if self._drag is None or not event.buttons() & Qt.MouseButton.MiddleButton:
            return
        scale, corner = self._view()
        middle = corner + QPointF(self.width(), self.height()) / (2 * scale)
        self._held = middle - (event.position() - self._drag) / scale
        self._drag = event.position()
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag = None
            self.setCursor(Qt.CursorShape.CrossCursor)

    def wheelEvent(self, event):
        if not self.editable:
            event.ignore()
            return
        turns = event.angleDelta().y() / 120
        if not turns:
            return
        scale, corner = self._view()
        cursor = corner + event.position() / scale  # this spot stays under the cursor
        self.span = min(max(self.span * 0.85 ** turns, CLOSEST), WIDEST)
        scale = self.width() / self.span
        self._held = cursor + (QPointF(self.width(), self.height()) / 2 - event.position()) / scale
        self.update()

    def animate_in(self, start: float) -> None:
        animation = QVariantAnimation(self, duration=170)
        animation.setStartValue(start)
        animation.setEndValue(1.0)
        animation.valueChanged.connect(lambda v: (setattr(self, "grow", v), self.update()))
        animation.start()


def _short(path: str) -> str:
    parts = Path(path).stem.split("_")
    return f"{parts[0]}_{parts[-1]}" if len(parts) > 2 else Path(path).stem


class _Legend(QWidget):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.setFixedSize(22, 22)

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        qp.setPen(Qt.PenStyle.NoPen)
        qp.setBrush(QColor("#5c665e"))
        qp.drawRoundedRect(self.rect(), 5, 5)
        draw_mark(qp, QPointF(11, 11), self.kind, 0.65 if self.kind == "mine" else 0.8)


def legend_row() -> QHBoxLayout:
    """What the three mark styles mean."""
    row = QHBoxLayout()
    for kind, text in (("mine", "My Mark"), ("calculated", "Calculated"), ("auto", "Auto-Mark")):
        symbol, label = _Legend(kind), QLabel(text)
        if kind == "auto":
            for widget in (symbol, label):
                widget.setToolTip("A mark Auto-Mark made. A faint one beside your own mark is "
                                  "only for comparison; no calculation uses it.")
        row.addWidget(symbol)
        row.addWidget(label)
        row.addSpacing(4)
    row.addStretch(1)
    return row


class PointCard(Card):
    closed = Signal()

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.name: str | None = None
        self.pending: list[float] | None = None
        self.current = ""  # the photo in the editor
        self._order: list[str] = []
        self._views: dict[str, PhotoView] = {}
        self._pictures: dict[str, tuple] = {}
        self._loader: _Crops | None = None

        head = QHBoxLayout()
        self.title = QLabel(alignment=Qt.AlignmentFlag.AlignHCenter)
        self.title.setProperty("heading", True)
        cross = button("✕", self.request_close)
        cross.setObjectName("flat")
        cross.setFixedWidth(30)
        cross.setToolTip("Close (Esc)")
        head.addSpacing(30)
        head.addWidget(self.title, 1)
        head.addWidget(cross)
        self.body.addLayout(head)

        inside = QWidget(objectName="plain")
        column = QVBoxLayout(inside)
        column.setContentsMargins(0, 0, 6, 0)
        column.setSpacing(6)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inside)
        scroll.viewport().setAutoFillBackground(False)
        inside.setAutoFillBackground(False)
        self.body.addWidget(scroll, 1)

        self.fields: dict[str, QLineEdit] = {}
        self.units: dict[str, QLabel] = {}
        top = QGridLayout()
        top.setVerticalSpacing(2)
        top.addWidget(muted("Label"), 0, 0)
        top.addWidget(self._field("name"), 1, 0)
        top.addWidget(muted("Type"), 0, 1)
        segment = QWidget(objectName="segment")
        row = QHBoxLayout(segment)
        row.setContentsMargins(3, 3, 3, 3)
        self.types = {}
        for role, text in ((ROLE_CONTROL, "Control"), (ROLE_CHECK, "Check")):
            chip = button(text, lambda r=role: self._set_role(r))
            chip.setProperty("chip", True)
            chip.setCheckable(True)
            row.addWidget(chip)
            self.types[role] = chip
        top.addWidget(segment, 1, 1)
        top.setColumnStretch(0, 1)
        top.setColumnStretch(1, 1)
        column.addLayout(top)
        xyz = QGridLayout()
        xyz.setVerticalSpacing(2)
        for i in range(3):
            xyz.setColumnStretch(i, 1)
        for i, (key, text) in enumerate((("e", "X"), ("n", "Y"), ("z", "Z"))):
            label = self.units[text] = muted(text)
            xyz.addWidget(label, 0, i)
            xyz.addWidget(self._field(key), 1, i)
        column.addLayout(xyz)
        accuracy = QGridLayout()
        accuracy.setVerticalSpacing(2)
        for i, (key, text) in enumerate((("acc_h", "Horizontal Accuracy"),
                                         ("acc_v", "Vertical Accuracy"))):
            label = self.units[text] = muted(text)
            accuracy.addWidget(label, 0, i)
            accuracy.addWidget(self._field(key), 1, i)
        column.addLayout(accuracy)

        self.values: dict[str, QLabel] = {}
        self._rows: list[QBoxLayout] = []
        for key, text in (("marks", "Number of Marked Images"), ("variance", "σ₀² (px²)")):
            line = QHBoxLayout()
            line.addWidget(muted(text), 1)
            value = self.values[key] = QLabel()
            value.setStyleSheet("font-weight: 600;")
            line.addWidget(value)
            column.addLayout(line)
        for key, text in (("theoretical", "Theoretical Error"),
                          ("ray", "Maximal Orthogonal Ray Distance"),
                          ("error", "Error to Control Initial Position"),
                          ("initial", "Initial Position"), ("computed", "Computed Position")):
            line = QFrame()
            line.setProperty("rule", True)
            line.setFixedHeight(1)
            column.addWidget(line)
            label = self.units[text] = muted(text)
            value = self.values[key] = QLabel()
            value.setTextFormat(Qt.TextFormat.RichText)
            value.setWordWrap(True)
            both = QBoxLayout(QBoxLayout.Direction.TopToBottom)
            both.setSpacing(2)
            both.addWidget(label, 1)
            both.addWidget(value)
            self._rows.append(both)
            column.addLayout(both)

        images = QHBoxLayout()
        self.count = QLabel()
        images.addWidget(self.count, 1)
        self.auto_button = button("Auto-Mark", self._auto_mark)
        self.auto_button.setObjectName("blue")
        images.addWidget(self.auto_button)
        column.addSpacing(6)
        column.addLayout(images)
        column.addLayout(legend_row())

        self.editor_frame = QFrame(objectName="editor")
        inner = QVBoxLayout(self.editor_frame)
        inner.setContentsMargins(3, 3, 3, 6)
        self.editor_slot = QVBoxLayout()
        inner.addLayout(self.editor_slot)
        caption = QHBoxLayout()
        caption.setContentsMargins(6, 0, 6, 0)
        self.editor_name, self.editor_note = QLabel(), QLabel(objectName="note")
        caption.addWidget(self.editor_name, 1)
        caption.addWidget(self.editor_note)
        inner.addLayout(caption)
        self.warning = QLabel("Apply or cancel this mark first.", objectName="warn")
        self.warning.setContentsMargins(6, 0, 6, 0)
        inner.addWidget(self.warning)
        self.choices = QWidget()
        row = QHBoxLayout(self.choices)
        row.setContentsMargins(6, 0, 6, 0)
        row.addWidget(button("Cancel", self.cancel_mark), 1)
        row.addWidget(button("Apply", self.apply_mark, primary=True), 1)
        inner.addWidget(self.choices)
        column.addWidget(self.editor_frame)
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        self._columns = 2
        column.addLayout(self.grid)
        column.addStretch(1)
        for signal in (state.points_changed, state.products_changed):
            signal.connect(self.refresh)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        wide = self.width() >= WIDE
        way = QBoxLayout.Direction.LeftToRight if wide else QBoxLayout.Direction.TopToBottom
        for row in self._rows:
            row.setDirection(way)
        for key in ("theoretical", "ray", "error", "initial", "computed"):
            self.values[key].setWordWrap(not wide)
        columns = 3 if wide else 2
        if columns != self._columns:
            self._columns = columns
            if self.name is not None and self._order:
                self._layout()

    def _field(self, key: str) -> QLineEdit:
        field = self.fields[key] = QLineEdit()
        field.setMinimumWidth(40)
        field.returnPressed.connect(lambda k=key: self._save(k))
        return field

    # The point ------------------------------------------------------------

    @property
    def point(self) -> GroundPoint | None:
        return next((p for p in self.state.project.points if p.name == self.name), None)

    def show_point(self, name: str) -> bool:
        """False when an unsaved mark keeps the card on the point it has."""
        if name == self.name:
            return True
        if self.pending is not None:
            self._complain()
            return False
        self.name, self.current, self._order, self._pictures = name, "", [], {}
        self.refresh()
        return True

    def request_close(self) -> bool:
        if self.pending is not None:
            self._complain()
            return False
        self.clear()
        self.closed.emit()
        return True

    def clear(self) -> None:
        self._stop_loading()
        self.name, self.pending, self.current = None, None, ""

    def _stop_loading(self) -> None:
        if self._loader is not None:
            self._loader.stop = True
            self._loader.wait()
            self._loader = None

    def _photos(self, point: GroundPoint, cams: dict, at) -> list[tuple[str, list | None]]:
        """Every photo with the point in it, and where it should be there."""
        out = []
        for photo in self.state.project.photos:
            calculated = None
            if photo.path in cams and at is not None:
                pixel = automark._project(cams[photo.path], at)
                if pixel is not None and 0 <= pixel[0] < photo.width and 0 <= pixel[1] < photo.height:
                    calculated = [float(pixel[0]), float(pixel[1])]
            marked = photo.path in point.marks
            if marked or (calculated and photo.enabled):
                off = (math.hypot(calculated[0] - photo.width / 2, calculated[1] - photo.height / 2)
                       if calculated else math.inf)
                out.append(((not marked, off, photo.name), photo.path, calculated))
        return [(path, calculated) for _, path, calculated in sorted(out, key=lambda x: x[0])]

    def refresh(self) -> None:
        if self.name is None:
            return
        point = self.point
        if point is None:  # deleted elsewhere
            self.clear()
            self.closed.emit()
            return
        project = self.state.project
        unit, d = project.crs.unit, project.crs.decimals
        cams = automark.cameras(project)
        found = automark.stats(project, point, cams)
        self.title.setText(f"{'Check' if point.role == ROLE_CHECK else 'Control'} Point {point.name}")
        for key, field in self.fields.items():
            value = getattr(point, key)
            field.setText(value if key == "name" else f"{value:.{d}f}")
            field.setCursorPosition(0)
        for role, chip in self.types.items():
            chip.setChecked(point.role == role)
        for text, label in self.units.items():
            label.setText(f"{text} ({unit})")
        axes = "&nbsp;&nbsp; ".join
        self.values["marks"].setText(str(sum(k in cams for k in point.marks)))
        self.values["variance"].setText(f"{found['variance']:.2f}" if found else "–")
        for key in ("theoretical", "ray", "error", "initial", "computed"):
            if key == "initial":
                numbers = [f"{v:,.{d}f}" for v in (point.e, point.n, point.z)]
            elif found is None:
                numbers = ["–"] * 3
            elif key == "computed":
                numbers = [f"{v:,.{d}f}" for v in found[key]]
            else:
                sign = "+" if key == "error" else ""
                numbers = [f"{v:{sign}.{d}f}" for v in found[key]]
            self.values[key].setText(axes(f"<span style='color:#7b877d'>{a}</span> <b>{v}</b>"
                                          for a, v in zip("XYZ", numbers)))

        at = None  # the point, measured from the model's origin
        if found is not None:
            at = found["computed"] - project.results.model["origin"]
        elif project.results.model:
            at = automark.np.array([point.e, point.n, point.z]) - project.results.model["origin"]
        photos = self._photos(point, cams, at)
        marked = sum(path in point.marks for path, _ in photos)
        self.count.setText(f"<b>Images</b>&nbsp; {marked} of {len(photos)} marked")
        manual = sum(k in cams for k in point.marks if k not in point.auto)
        self.auto_button.setEnabled(manual >= 2)
        self.auto_button.setToolTip("Find your marked spot in the other photos" if manual >= 2 else
                                    "Calibrate first, then mark 2 or more photos by hand")
        self._build(point, photos, found["miss"] if found else {})

    # Photos ---------------------------------------------------------------

    def _build(self, point: GroundPoint, photos: list, miss: dict) -> None:
        # The order is fixed while the point is open, so photos don't jump about.
        known = {path for path, _ in photos}
        self._order = [p for p in self._order if p in known]
        self._order += [path for path, _ in photos if path not in self._order]
        self._calculated = dict(photos)
        self._miss = miss
        if self.current not in known:
            self.current, self.pending = (self._order[0] if self._order else ""), None
        self._layout()
        wanted = []
        for path in [self.current, *self._order]:
            spot = point.marks.get(path) or self._calculated.get(path)
            if path and spot and path not in self._pictures:
                wanted.append((path, spot[0], spot[1]))
        if wanted:
            self._stop_loading()
            self._loader = _Crops(wanted, self)
            self._loader.ready.connect(self._loaded)
            self._loader.start()

    def _loaded(self, path: str, image: QImage, left: int, top: int) -> None:
        self._pictures[path] = image, left, top
        view = self._views.get(path)
        if view is not None:
            view.set_image(image, left, top)

    def _fill(self, view: PhotoView) -> None:
        point, path = self.point, view.path
        mark = point.marks.get(path)
        view.calculated = self._calculated.get(path)
        view.auto = mark if path in point.auto else point.compare.get(path)
        view.mine = mark if mark and path not in point.auto else None
        if view.editable and self.pending is not None:
            view.mine = self.pending
        if path in self._pictures:
            view.set_image(*self._pictures[path])
        view.update()

    def _layout(self) -> None:
        """The chosen photo large in the editor, the others small in their order."""
        editor = next((v for v in self._views.values() if v.editable), None)
        keep = editor if editor is not None and editor.path == self.current else None
        for view in self._views.values():
            if view is not keep:
                view.hide()
                view.deleteLater()
        while self.grid.count():
            item = self.grid.takeAt(0).widget()
            item.hide()
            item.deleteLater()
        self._views = {}
        for column in range(3):
            self.grid.setColumnStretch(column, 1 if column < self._columns else 0)
        self.editor_frame.setVisible(bool(self.current))
        if not self.current:
            return
        if keep is None:
            keep = PhotoView(self.current, editable=True)
            keep.clicked.connect(self._place)
            self.editor_slot.addWidget(keep)
        self._views[self.current] = keep
        self._fill(keep)
        for i, path in enumerate(p for p in self._order if p != self.current):
            cell = QWidget()
            column = QVBoxLayout(cell)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(1)
            view = self._views[path] = PhotoView(path)
            view.clicked.connect(lambda _, p=path: self.choose(p))
            self._fill(view)
            column.addWidget(view)
            line = QHBoxLayout()
            line.addWidget(muted(_short(path)), 1)
            state = QLabel()
            state.setText(self._state(path))
            line.addWidget(state)
            column.addLayout(line)
            self.grid.addWidget(cell, i // self._columns, i % self._columns)
        self._caption()

    def _state(self, path: str) -> str:
        point = self.point
        if path not in point.marks:
            return "<span style='color:#8a938b'>not marked</span>"
        miss = f"&nbsp; {self._miss[path]:.1f} px" if path in self._miss else ""
        if path in point.auto:
            return f"<span style='color:{theme.tone('#2f7fe0')}'>auto{miss}</span>"
        return f"<span style='color:{theme.STRONG}'>✓ marked{miss}</span>"

    def _caption(self) -> None:
        moved = self.pending is not None
        self.editor_name.setText(Path(self.current).name)
        self.editor_note.setText("Mark Moved" if moved else self._state(self.current))
        self.editor_note.setProperty("moved", moved)
        self.editor_note.style().polish(self.editor_note)
        self.choices.setVisible(moved)
        self.warning.hide()
        self._frame(False)

    def _frame(self, bad: bool) -> None:
        self.editor_frame.setProperty("bad", bad)
        self.editor_frame.style().polish(self.editor_frame)

    def _complain(self) -> None:
        self.warning.show()
        self._frame(True)
        shake(self.editor_frame)

    def choose(self, path: str) -> None:
        """Swap a small photo into the editor."""
        if path == self.current:
            return
        if self.pending is not None:
            self._complain()
            return
        previous, self.current = self.current, path
        self._layout()
        self._views[path].animate_in(0.6)
        if previous in self._views:
            self._views[previous].animate_in(1.35)

    def _place(self, at) -> None:
        self.pending = at
        self._fill(self._views[self.current])
        self._caption()

    def cancel_mark(self) -> None:
        self.pending = None
        self._fill(self._views[self.current])
        self._caption()

    def apply_mark(self) -> None:
        point = self.point
        if point is None or self.pending is None:
            return
        point.set_mark(self.current, self.pending)
        self.pending = None
        self.state.touch(self.state.points_changed)  # refreshes the calculated marks

    # Edits ----------------------------------------------------------------

    def _save(self, key: str) -> None:
        point, text = self.point, self.fields[key].text().strip()
        if point is None:
            return
        if key == "name":
            if not text or any(p.name == text for p in self.state.project.points if p is not point):
                QMessageBox.warning(self, "Label", "Each point needs its own label.")
                self.refresh()
                return
            value = self.name = text
        else:
            try:
                value = float(text.replace(",", ""))
                if not math.isfinite(value) or (key.startswith("acc") and value <= 0):
                    raise ValueError
            except ValueError:
                QMessageBox.warning(self, "Control Point", f"“{text}” is not a number that works here.")
                self.refresh()
                return
        if getattr(point, key) != value:
            setattr(point, key, value)
            self.state.touch(self.state.points_changed)

    def _set_role(self, role: str) -> None:
        point = self.point
        if point is not None and point.role != role:
            point.role = role
            self.state.touch(self.state.points_changed)
        else:
            self.refresh()

    def _auto_mark(self) -> None:
        if self.pending is not None:
            self._complain()
            return
        actions.auto_mark(self.state, self, self.point)
