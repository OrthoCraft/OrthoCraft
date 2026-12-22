"""Plan view: orthomosaic, camera and ground points, and linework.

The view keeps its own centre and scale in double precision, so full State
Plane coordinates are never pushed through a 32-bit transform.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF,
                           QTransform)
from PySide6.QtWidgets import QWidget

from photogrammetry.core import crs as crs_mod
from photogrammetry.core.project import (KIND_POINT, KIND_POLYGON, ROLE_CHECK, ROLE_CONTROL,
                                        UNITS)
from photogrammetry.core.raster import Raster

from . import theme
from .basemap import ATTRIBUTION, MAX_ZOOM, TILE, Tiles, corner_of, tile_of
from .state import TOOL_SELECT, AppState

CONTROL_COLOR = QColor("#f47230")
CHECK_COLOR = QColor("#00b894")
OFF_COLOR = QColor("#9c9c9c")
PHOTO_COLOR = QColor("#338ced")
FLAG_COLOR = QColor("#f2695c")
CLICK_SLOP = 4  # px of movement before a press becomes a drag
HIT_RADIUS = 8


def to_qimage(rgba: np.ndarray) -> QImage:
    h, w = rgba.shape[:2]
    return QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


class MapView(QWidget):
    cursor_moved = Signal(str)
    photo_clicked = Signal(int)
    photo_double_clicked = Signal(int)
    photos_boxed = Signal(list)
    point_clicked = Signal(str)

    def __init__(self, state: AppState, *, linework: bool = True, photos: bool = False,
                 basemap: bool = False):
        super().__init__()
        self.state = state
        self.linework, self.show_photos = linework, photos
        self.show_points = True
        self.highlight_photo: int | None = None
        self.highlight_point: str | None = None
        self.placeholder = "Nothing to show yet"
        self._raster: Raster | None = None
        self._overview = None  # (QImage, extent)
        self._detail = None
        self._center = [0.0, 0.0]
        self._scale = 1.0  # px per project unit
        self._press = self._last = None
        self._dragging = False
        self._hover: QPointF | None = None
        self._fitted = False
        self._positions: list = []
        self._cs = state.project.crs  # system the view is drawn in
        self._tiles = Tiles(self) if basemap else None
        if self._tiles:
            self._tiles.loaded.connect(self.update)
        self._imagery = False
        self._imagery_on = True
        self._box: QRectF | None = None  # Shift+drag selection of photos
        self._timer = QTimer(self, singleShot=True, interval=60)
        self._timer.timeout.connect(self._load_detail)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(240, 200)
        state.features_changed.connect(self.update)
        for signal in (state.points_changed, state.photos_changed, state.crs_changed):
            signal.connect(self.refresh)

    # Content -------------------------------------------------------------

    def set_raster(self, raster: Raster | None) -> None:
        self._raster, self._overview, self._detail = raster, None, None
        if raster is not None:
            got = raster.read_rgba(2048)
            self._overview = (to_qimage(got[0]), got[1]) if got else None
        self.fit()

    def refresh(self) -> None:
        cs = self.state.project.crs
        if cs.is_local and not (self.show_points or self.linework):
            # Nothing else is drawn here, so GPS can be shown in its UTM zone.
            fix = next((p for p in self.state.project.photos if p.geolocated), None)
            if fix:
                cs = crs_mod.projected(crs_mod.utm_epsg(fix.lon, fix.lat), unit=cs.unit)
        self._cs = cs
        self._positions = ([crs_mod.photo_position(p, cs) for p in self.state.project.photos]
                           if self.show_photos else [])
        if not self._fitted:
            self.fit()
        self.update()

    def _extent(self):
        if self._raster is not None:
            return self._raster.bounds
        xy = [p[:2] for p in self._positions if p]
        if self.show_points:
            xy += [(p.e, p.n) for p in self.state.project.points]
        if self.linework:
            xy += [v[:2] for f in self.state.project.features for v in f.vertices]
        if not xy:
            return None
        a = np.array(xy, float)
        return (*a.min(0), *a.max(0))

    def fit(self) -> None:
        extent = self._extent()
        if extent is None:
            self._fitted = False
            self.update()
            return
        w, s, e, n = (float(v) for v in extent)
        self._center = [(w + e) / 2, (s + n) / 2]
        self._scale = 0.92 * min(max(self.width(), 200) / max(e - w, 10),
                                 max(self.height(), 150) / max(n - s, 10))
        self._fitted = self.isVisible()
        self._schedule_detail()
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._fitted:
            QTimer.singleShot(0, self.fit)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_detail()

    # Coordinates ---------------------------------------------------------

    def to_screen(self, e: float, n: float) -> QPointF:
        return QPointF((e - self._center[0]) * self._scale + self.width() / 2,
                       (self._center[1] - n) * self._scale + self.height() / 2)

    def to_world(self, p: QPointF) -> tuple[float, float]:
        return ((p.x() - self.width() / 2) / self._scale + self._center[0],
                self._center[1] - (p.y() - self.height() / 2) / self._scale)

    def _visible_bounds(self):
        w, n = self.to_world(QPointF(0, 0))
        e, s = self.to_world(QPointF(self.width(), self.height()))
        return w, s, e, n

    def _schedule_detail(self) -> None:
        if self._raster is not None:
            self._timer.start()

    def _load_detail(self) -> None:
        if self._raster is None:
            return
        size = int(max(self.width(), self.height()) * self.devicePixelRatioF())
        got = self._raster.read_rgba(min(size, 4096), self._visible_bounds())
        self._detail = (to_qimage(got[0]), got[1]) if got else None
        self.update()

    # Painting ------------------------------------------------------------

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.fillRect(self.rect(), QColor(theme.VIEWPORT))
        if self._extent() is None and not self.state.draft:
            qp.setPen(QColor(theme.MUTED))
            qp.drawText(self.rect().adjusted(20, 20, -20, -20),
                        Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.placeholder)
            return
        self._imagery = self._paint_basemap(qp)
        qp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._scale < 4)
        for layer in (self._overview, self._detail):
            if layer:
                image, (w, s, e, n) = layer
                qp.drawImage(QRectF(self.to_screen(w, n), self.to_screen(e, s)), image)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.show_photos:
            self._paint_path(qp)
            self._paint_photos(qp)
        if self.show_points:
            self._paint_points(qp)
        if self.linework:
            self._paint_features(qp)
        if self._box is not None:
            qp.setPen(QPen(QColor("white"), 1.5, Qt.PenStyle.DashLine))
            qp.setBrush(QColor(255, 255, 255, 50))
            qp.drawRect(self._box.normalized())
        self._paint_scale_bar(qp)
        if self._imagery:
            self._paint_attribution(qp)

    def set_imagery(self, on: bool) -> None:
        self._imagery_on = on
        self.update()

    def _paint_basemap(self, qp) -> bool:
        if not self._imagery_on or not self._tiles or self._cs.is_local or self._extent() is None:
            return False
        cs = self._cs
        w, s, e, n = self._visible_bounds()
        corners = [crs_mod.to_lonlat(cs, x, y) for x, y in ((w, n), (e, n), (e, s), (w, s))]
        if not all(math.isfinite(v) for c in corners for v in c):
            return False
        lons, lats = zip(*corners)
        # One tile pixel per screen pixel, as near as the zoom levels allow.
        metres = UNITS[cs.unit] / self._scale / self.devicePixelRatioF()
        z = round(math.log2(156543.03 * math.cos(math.radians(sum(lats) / 4)) / metres))
        z = min(max(z, 0), MAX_ZOOM)
        x0, y0 = (math.floor(v) for v in tile_of(min(lons), max(lats), z))
        x1, y1 = (math.floor(v) for v in tile_of(max(lons), min(lats), z))
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 120:
            return False
        drawn = False
        qp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                found = self._tiles.best(z, x % 2 ** z, y)
                if not found:
                    continue
                image, (sx, sy, sw, sh) = found
                lon, lat = zip(*(corner_of(i, j, z) for i, j in
                                 ((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1))))
                es, ns = crs_mod.from_lonlat(cs, lon, lat)
                quad = QPolygonF([self.to_screen(a, b) for a, b in zip(es, ns)])
                unit = QPolygonF([QPointF(0, 0), QPointF(TILE, 0), QPointF(TILE, TILE),
                                  QPointF(0, TILE)])
                transform = QTransform()
                if QTransform.quadToQuad(unit, quad, transform):
                    qp.setTransform(transform)
                    # Slightly oversize so that no seams show between tiles.
                    qp.drawImage(QRectF(0, 0, TILE + 0.7, TILE + 0.7), image,
                                 QRectF(sx, sy, sw, sh))
                    drawn = True
        qp.resetTransform()
        return drawn

    def _paint_attribution(self, qp):
        font = qp.font()
        small = QFont(font)
        small.setPointSizeF(7)
        qp.setFont(small)
        width = qp.fontMetrics().horizontalAdvance(ATTRIBUTION)
        _label(qp, QPointF(max(self.width() - width - 6, 4), self.height() - 5), ATTRIBUTION)
        qp.setFont(font)

    def _paint_path(self, qp):
        """The flight path, joining photos in the order they were taken."""
        photos = self.state.project.photos
        order = sorted((i for i, pos in enumerate(self._positions) if pos),
                       key=lambda i: (photos[i].timestamp, photos[i].name))
        if len(order) < 2:
            return
        line = QPolygonF([self.to_screen(*self._positions[i][:2]) for i in order])
        qp.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in ((QColor(0, 0, 0, 110), 3), (QColor(255, 255, 255, 220), 1.2)):
            qp.setPen(QPen(color, width))
            qp.drawPolyline(line)

    def _paint_photos(self, qp):
        for i, pos in enumerate(self._positions):
            if pos:
                on = self.state.project.photos[i].enabled
                current = i == self.highlight_photo
                qp.setPen(QPen(QColor("white"), 2 if current else 1))
                flagged = self.state.project.photos[i].quality not in ("", "OK")
                qp.setBrush(OFF_COLOR if not on else FLAG_COLOR if flagged else PHOTO_COLOR)
                r = 8.5 if current else 6
                qp.drawEllipse(self.to_screen(*pos[:2]), r, r)

    def _paint_points(self, qp):
        for p in self.state.project.points:
            c = self.to_screen(p.e, p.n)
            color = {ROLE_CONTROL: CONTROL_COLOR, ROLE_CHECK: CHECK_COLOR}.get(p.role, OFF_COLOR)
            r = 9 if p.name == self.highlight_point else 6.5
            qp.setPen(QPen(QColor("white"), 1.5))
            qp.setBrush(color)
            if p.role == ROLE_CHECK:
                qp.drawRect(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r))
            else:
                qp.drawPolygon(QPolygonF([c + QPointF(0, -r - 1), c + QPointF(r, r - 1),
                                          c + QPointF(-r, r - 1)]))
            _label(qp, c + QPointF(r + 3, 4), p.name)

    def _path(self, vertices, closed):
        path = QPainterPath(self.to_screen(*vertices[0][:2]))
        for v in vertices[1:]:
            path.lineTo(self.to_screen(*v[:2]))
        if closed:
            path.closeSubpath()
        return path

    def _paint_features(self, qp):
        project = self.state.project
        for i, f in enumerate(project.features):
            layer = project.layer(f.layer)
            if not layer or not layer.visible:
                continue
            selected = i == self.state.selected
            color = QColor("white") if selected else QColor(layer.color)
            qp.setBrush(Qt.BrushStyle.NoBrush)
            if f.kind == KIND_POINT:
                c = self.to_screen(*f.vertices[0][:2])
                qp.setPen(QPen(color, 3 if selected else 2))
                qp.drawLine(c + QPointF(-6, 0), c + QPointF(6, 0))
                qp.drawLine(c + QPointF(0, -6), c + QPointF(0, 6))
                continue
            path = self._path(f.vertices, f.kind == KIND_POLYGON)
            qp.setPen(QPen(color, 4 if selected else 2))
            qp.drawPath(path)
            if selected:
                qp.setBrush(color)
                for v in f.vertices:
                    qp.drawEllipse(self.to_screen(*v[:2]), 3.5, 3.5)
        draft = self.state.draft
        if draft:
            layer = project.layer(self.state.active_layer)
            color = QColor(layer.color if layer else "white")
            qp.setBrush(Qt.BrushStyle.NoBrush)
            qp.setPen(QPen(color, 2))
            qp.drawPath(self._path(draft, False))
            if self._hover:
                qp.setPen(QPen(color, 1, Qt.PenStyle.DashLine))
                qp.drawLine(self.to_screen(*draft[-1][:2]), self._hover)
            qp.setPen(Qt.PenStyle.NoPen)
            qp.setBrush(color)
            for v in draft:
                qp.drawEllipse(self.to_screen(*v[:2]), 3.5, 3.5)

    def _paint_scale_bar(self, qp):
        target = 120 / self._scale
        magnitude = 10 ** math.floor(math.log10(target))
        length = max(k for k in (1, 2, 5, 10) if k * magnitude <= target) * magnitude
        y, x = self.height() - 16, 16
        # Outlined white over imagery, plain ink over the pale empty background.
        over_image = self._raster is not None or self._imagery
        lines = ((QColor("black"), 5), (QColor("white"), 2)) if over_image else (
            (QColor(theme.INK), 2),)
        for color, width in lines:
            qp.setPen(QPen(color, width))
            qp.drawLine(QPointF(x, y), QPointF(x + length * self._scale, y))
        text = f"{length:g} {self._cs.unit}"
        if over_image:
            _label(qp, QPointF(x, y - 8), text)
        else:
            qp.setPen(QColor(theme.INK))
            qp.drawText(QPointF(x, y - 8), text)

    # Input ---------------------------------------------------------------

    def wheelEvent(self, event):
        pos = event.position()
        before = self.to_world(pos)
        self._scale = min(max(self._scale * 1.0015 ** event.angleDelta().y(), 1e-4), 1e4)
        after = self.to_world(pos)
        self._center[0] += before[0] - after[0]
        self._center[1] += before[1] - after[1]
        self._schedule_detail()
        self.update()

    def mousePressEvent(self, event):
        self._press = self._last = event.position()
        self._dragging = event.button() == Qt.MouseButton.MiddleButton
        if (self.show_photos and event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._box = QRectF(event.position(), event.position())

    def mouseMoveEvent(self, event):
        pos = event.position()
        self._hover = pos
        if self._box is not None:
            self._box.setBottomRight(pos)
            self.update()
            return
        if self._press is not None:
            if (pos - self._press).manhattanLength() > CLICK_SLOP:
                self._dragging = True
            if self._dragging:
                d = pos - self._last
                self._center[0] -= d.x() / self._scale
                self._center[1] += d.y() / self._scale
                self._schedule_detail()
            self._last = pos
        if self._extent() is not None:
            e, n = self.to_world(pos)
            z = self.state.elevation(e, n)
            d = self.state.project.crs.decimals
            self.cursor_moved.emit(f"E {e:,.{d}f}   N {n:,.{d}f}"
                                   + ("" if z is None else f"   Z {z:,.{d}f}"))
        if self._dragging or self.state.draft:
            self.update()

    def mouseReleaseEvent(self, event):
        if self._box is not None:
            box, self._box, self._press = self._box.normalized(), None, None
            inside = [i for i, p in enumerate(self._positions)
                      if p and box.contains(self.to_screen(*p[:2]))]
            if inside:
                self.photos_boxed.emit(inside)
            self.update()
            return
        click, self._press = not self._dragging, None
        self._dragging = False
        if event.button() == Qt.MouseButton.RightButton:
            if self.linework:
                self.state.finish()
        elif click and event.button() == Qt.MouseButton.LeftButton:
            self._click(event.position())

    def mouseDoubleClickEvent(self, event):
        for i, p in enumerate(self._positions):
            if p and (self.to_screen(*p[:2]) - event.position()).manhattanLength() <= HIT_RADIUS:
                self.photo_double_clicked.emit(i)
                return

    def leaveEvent(self, event):
        self._hover = None
        self.update()

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.state.finish()
        elif key == Qt.Key.Key_Escape:
            self.state.cancel()
        elif key == Qt.Key.Key_Backspace:
            self.state.undo_vertex()
        elif key == Qt.Key.Key_Delete:
            self.state.delete_selected()
        else:
            super().keyPressEvent(event)

    def _click(self, pos: QPointF):
        if self.linework and self.state.drawing:
            if self._extent() is None:
                return
            e, n = self.to_world(pos)
            self.state.add_vertex(e, n, self.state.elevation(e, n))
        elif self.linework and self.state.tool == TOOL_SELECT:
            self.state.select(self._feature_at(pos))
        else:
            for i, p in enumerate(self._positions):
                if p and (self.to_screen(*p[:2]) - pos).manhattanLength() <= HIT_RADIUS:
                    self.photo_clicked.emit(i)
                    return
            if self.show_points:
                for p in self.state.project.points:
                    if (self.to_screen(p.e, p.n) - pos).manhattanLength() <= HIT_RADIUS * 1.5:
                        self.point_clicked.emit(p.name)
                        return

    def _feature_at(self, pos: QPointF) -> int | None:
        best, found = HIT_RADIUS, None
        for i, f in enumerate(self.state.project.features):
            layer = self.state.project.layer(f.layer)
            if not layer or not layer.visible:
                continue
            pts = [self.to_screen(*v[:2]) for v in f.vertices]
            if f.kind == KIND_POLYGON:
                pts.append(pts[0])
            for a, b in zip(pts, pts[1:] or pts):
                d = _segment_distance(pos, a, b)
                if d < best:
                    best, found = d, i
        return found


def _segment_distance(p: QPointF, a: QPointF, b: QPointF) -> float:
    ab, ap = b - a, p - a
    length = ab.x() ** 2 + ab.y() ** 2
    t = 0 if length == 0 else max(0, min(1, (ap.x() * ab.x() + ap.y() * ab.y()) / length))
    d = ap - ab * t
    return math.hypot(d.x(), d.y())


def _label(qp: QPainter, at: QPointF, text: str) -> None:
    qp.setPen(QColor(0, 0, 0, 200))
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        qp.drawText(at + QPointF(dx, dy), text)
    qp.setPen(QColor("white"))
    qp.drawText(at, text)
