"""Plan view: orthomosaic, camera and ground points, and linework.

The view keeps its own centre and scale in double precision, so full State
Plane coordinates are never pushed through a 32-bit transform.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QImage, QKeySequence, QPainter, QPainterPath, QPen,
                           QPolygonF,
                           QTransform)
from PySide6.QtWidgets import QWidget

from photogrammetry.core import breaklines, crs as crs_mod, linework as geometry
from photogrammetry.core import tiffexport
from photogrammetry.core.project import Feature, KIND_LINE, KIND_POINT, KIND_POLYGON, ROLE_CHECK, ROLE_CONTROL, UNITS
from photogrammetry.core.raster import Raster

from . import theme
from .basemap import ATTRIBUTION, MAX_ZOOM, TILE, Tiles, corner_of, tile_of
from .snapping import line_snap
from .state import TOOL_ARC, TOOL_SELECT, AppState

CONTROL_COLOR = QColor("#f47230")
EXPORT_COLOR = QColor("#00e5ff")  # the drawn export bounds
CHECK_COLOR = QColor("#00b894")
OFF_COLOR = QColor("#9c9c9c")
PHOTO_COLOR = QColor("#338ced")
FLAG_COLOR = QColor("#f2695c")
MARK = "#22e05a"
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
    line_menu = Signal(str, int, object)  # "point" or "piece", its number, where on screen
    outline_changed = Signal()  # the mosaic edit area was closed or cleared
    dismissed = Signal()  # Esc with no mosaic edit area: leave editing
    located = Signal(float, float)  # a click made while locating local points
    cropped = Signal(object)  # [(e, n), ...] drawn for export, None if dropped

    def __init__(self, state: AppState, *, linework: bool = True, photos: bool = False,
                 basemap: bool = False):
        super().__init__()
        self.state = state
        self.linework, self.show_photos = linework, photos
        self.show_points = True
        self.locating = False  # a click places a local point
        self.local_marks: list = []  # (name, e, n, picked)
        self.cropping = False  # clicks draw the export outline, a drag makes a box
        self.crop_points: list = []  # (e, n) clicked so far
        self.cameras_visible = True
        self.dot_radius = 6.0
        self.highlight_photo: int | None = None
        self.highlight_point: str | None = None
        self.placeholder = "Nothing to show yet"
        self._raster: Raster | None = None
        self._overview = None  # (QImage, extent)
        self._detail = None
        self._plain = {}  # the pixels as read, before any colour correction
        self.tone = None  # callable(rgba, extent) -> rgba, for imagery
        self._center = [0.0, 0.0]
        self._scale = 1.0  # px per project unit
        self._press = self._last = None
        self._dragging = False
        self._handle: tuple | None = None  # ("point" or "piece", number) being dragged
        self._moved = False
        self._doubled = False
        self._hover: QPointF | None = None
        self._snap: tuple | None = None  # (kind, [e, n, z]) under the cursor
        self._fitted = False
        self.outlining = False  # clicks draw the area of a mosaic edit
        self.measure = None  # the Measure panel, while clicks draw outlines for it
        self._outline: list = []
        self._closed = False
        self._overlay = None  # (QImage, extent) of the edit being previewed
        self._filled: list = []  # outlines of generated areas, shown while editing
        self._positions: list = []
        self._backdrop = None  # extent of a picture shown to draw on, where there is no raster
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
        self._raster, self._overview, self._detail, self._plain = raster, None, None, {}
        if raster is not None:
            self._plain["overview"] = raster.read_rgba(2048)
            self._overview = self._toned("overview")
        self.fit()

    def set_backdrop(self, extent=None, image=None, satellite: bool = False) -> None:
        """Something to draw on where there is no raster: a picture, or satellite imagery.

        With no extent, the backdrop is taken away.
        """
        self._backdrop = extent
        if self._raster is None:
            self._overview = (image, extent) if image is not None else None
            self._detail = None
        if satellite and self._tiles is None:
            self._tiles = Tiles(self)
            self._tiles.loaded.connect(self.update)
        elif not satellite:
            self._tiles = None
        self.fit()

    def release_raster(self) -> None:
        """Let go of the file, keeping what is on screen."""
        self._raster = None

    def swap_raster(self, raster: Raster) -> None:
        """Read the picture again without moving the view."""
        self._raster = raster
        self._plain = {"overview": raster.read_rgba(2048)}
        self._overview, self._detail = self._toned("overview"), None
        self._schedule_detail()
        self.update()

    # Mosaic edit area ----------------------------------------------------

    def set_outlining(self, on: bool) -> None:
        self.outlining = on
        self._outline, self._closed, self._overlay = [], False, None
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_measure(self, panel) -> None:
        self.measure = panel
        self.setCursor(Qt.CursorShape.CrossCursor if panel else Qt.CursorShape.ArrowCursor)
        self.update()

    def _measure_click(self, pos: QPointF) -> None:
        corners = [c[:2] for c in self.measure.corners]
        if self._closes(corners, pos):
            self.measure.finish()
        else:
            e, n = self.to_world(pos)
            self.measure.add_corner(e, n, self.state.elevation(e, n))

    def _paint_measure(self, qp) -> None:
        outlines = [(m["outline"], m["name"], i == self.measure.picked())
                    for i, m in enumerate(self.measure.saved())]
        for corners, name, picked in outlines:
            shape = QPolygonF([self.to_screen(*c[:2]) for c in corners])
            qp.setBrush(QColor(77, 216, 255, 60) if picked else Qt.BrushStyle.NoBrush)
            qp.setPen(QPen(QColor(0, 0, 0, 180), 3.5))
            qp.drawPolygon(shape)
            qp.setBrush(Qt.BrushStyle.NoBrush)
            qp.setPen(QPen(QColor("#4dd8ff"), 2.4 if picked else 1.4))
            qp.drawPolygon(shape)
            box = shape.boundingRect()
            _label(qp, box.center() - QPointF(qp.fontMetrics().horizontalAdvance(name) / 2, -4), name)
        drawn = [c[:2] for c in self.measure.corners]
        points = [self.to_screen(*c) for c in drawn]
        if not points:
            return
        snapped = self._closes(drawn, self._hover)
        if self._hover is not None:
            points.append(points[0] if snapped else self._hover)
        qp.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in ((QColor(0, 0, 0, 190), 3.5), (QColor("#4dd8ff"), 1.8)):
            qp.setPen(QPen(color, width))
            qp.drawPolyline(QPolygonF(points))
        qp.setPen(QPen(QColor("black"), 1.2))
        qp.setBrush(QColor("#4dd8ff"))
        for p in points[:len(drawn)]:
            qp.drawEllipse(p, 4, 4)
        if snapped:
            self._paint_close(qp, drawn)

    def set_filled(self, areas: list) -> None:
        self._filled = areas
        self.update()

    def closed_outline(self) -> list | None:
        return list(self._outline) if self._closed else None

    def clear_outline(self) -> None:
        self._outline, self._closed, self._overlay = [], False, None
        self.outline_changed.emit()
        self.update()

    def outline_key(self, event) -> bool:
        """Esc while drawing export bounds, Esc and Ctrl+Z while editing the mosaic;
        True for those used up here.

        Also takes the ShortcutOverride, so the linework's own Esc and Ctrl+Z don't run."""
        undo = event.matches(QKeySequence.StandardKey.Undo)
        if self.cropping and event.key() == Qt.Key.Key_Escape:
            event.accept()
            if event.type() == QEvent.Type.KeyPress:
                self.cropped.emit(None)
            return True
        if self.measure and (undo or event.key() == Qt.Key.Key_Escape):
            event.accept()
            if event.type() == QEvent.Type.KeyPress:
                self.measure.step_back() if undo else self.measure.escape()
            return True
        if not self.outlining or not (undo or event.key() == Qt.Key.Key_Escape):
            return False
        event.accept()
        if event.type() != QEvent.Type.KeyPress:
            return True
        if undo:
            self._step_back()
        elif self._outline:
            self.clear_outline()
        else:
            self.dismissed.emit()
        return True

    def _step_back(self) -> None:
        """Open a closed area again, or take back its last corner."""
        if self._closed:
            self._closed, self._overlay = False, None
            self.outline_changed.emit()
        elif self._outline:
            self._outline.pop()
        self.update()

    def event(self, event):
        if (event.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress)
                and self.outline_key(event)):
            return True
        return super().event(event)

    def set_overlay(self, picture) -> None:
        """(rgba, extent) drawn over the mosaic, or None."""
        self._overlay = None
        if picture is not None:
            rgba, extent = picture
            if self.tone:
                rgba = self.tone(rgba.copy(), extent)
            self._overlay = to_qimage(np.ascontiguousarray(rgba)), extent
        self.update()

    def _outline_click(self, pos: QPointF) -> None:
        if self._closed:  # a new area
            self.clear_outline()
        if self._closes(self._outline, pos):
            self._close_outline()
            return
        self._outline.append(self.to_world(pos))
        self.update()

    def _closes(self, points: list, pos: QPointF | None) -> bool:
        """Whether a click here closes the outline on its first corner."""
        if pos is None or len(points) < 3:
            return False
        first = self.to_screen(*points[0])
        return math.hypot(first.x() - pos.x(), first.y() - pos.y()) <= geometry.SNAP_END

    def _paint_close(self, qp, points: list) -> None:
        """A ring on the first corner while the cursor is snapped to it."""
        qp.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in ((QColor(0, 0, 0, 190), 4.5), (QColor("white"), 2.2)):
            qp.setPen(QPen(color, width))
            qp.drawEllipse(self.to_screen(*points[0]), 9, 9)

    def _close_outline(self) -> None:
        if not self._closed and len(self._outline) >= 3:
            self._closed = True
            self.update()
            self.outline_changed.emit()

    def _paint_outline(self, qp) -> None:
        qp.setBrush(Qt.BrushStyle.NoBrush)
        for area in self._filled:
            shape = QPolygonF([self.to_screen(*p) for p in area])
            for color, width in ((QColor(0, 0, 0, 170), 3.5), (QColor("#ff5fd2"), 1.6)):
                qp.setPen(QPen(color, width))
                qp.drawPolygon(shape)
            _label(qp, shape.boundingRect().topLeft() + QPointF(2, -4), "generated")
        points = [self.to_screen(*p) for p in self._outline]
        if not points:
            return
        snapped = not self._closed and self._closes(self._outline, self._hover)
        if not self._closed and self._hover is not None:
            points.append(points[0] if snapped else self._hover)
        shape = QPolygonF(points)
        qp.setBrush(Qt.BrushStyle.NoBrush)
        for color, width, style in ((QColor(0, 0, 0, 190), 3.5, Qt.PenStyle.SolidLine),
                                    (QColor("#ffd23f"), 1.8, Qt.PenStyle.DashLine)):
            qp.setPen(QPen(color, width, style))
            if self._closed:
                qp.drawPolygon(shape)
            else:
                qp.drawPolyline(shape)
        qp.setPen(QPen(QColor("black"), 1.2))
        qp.setBrush(QColor("#ffd23f"))
        for p in points[:len(self._outline)]:
            qp.drawEllipse(p, 4, 4)
        if snapped:
            self._paint_close(qp, self._outline)

    def _toned(self, key: str):
        got = self._plain.get(key)
        if not got:
            return None
        rgba, extent = got
        if self.tone and not self._raster.is_elevation:
            rgba = self.tone(rgba, extent)
        return to_qimage(rgba), extent

    def retone(self) -> None:
        """Show the same pixels again after the colour correction changed."""
        self._overview, self._detail = self._toned("overview"), self._toned("detail")
        self.update()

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
        if self._backdrop is not None:
            return self._backdrop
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
        self._plain["detail"] = self._raster.read_rgba(min(size, 4096), self._visible_bounds())
        self._detail = self._toned("detail")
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
        for layer in (self._overview, self._detail, self._overlay):
            if layer:
                image, (w, s, e, n) = layer
                target = QRectF(self.to_screen(w, n), self.to_screen(e, s))
                if layer is self._overlay and target.width() * self.devicePixelRatioF() < image.width():
                    # Full-size pixels shrunk on screen would sparkle beside the rest.
                    image = image.scaled((target.size() * self.devicePixelRatioF()).toSize(),
                                         Qt.AspectRatioMode.IgnoreAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation)
                qp.drawImage(target, image)
        qp.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.show_photos and self.cameras_visible:
            self._paint_path(qp)
            self._paint_photos(qp)
        if self.show_points:
            self._paint_points(qp)
        if self.linework:
            self._paint_features(qp)
            if self.state.tool != KIND_POLYGON:  # an outline shows a ring instead
                self._paint_snap(qp)
        if self.outlining:
            self._paint_outline(qp)
        if self.measure:
            self._paint_measure(qp)
        if self.locating:
            self._paint_local(qp)
        if self._raster is not None:
            self._paint_export_bounds(qp)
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
                r = self.dot_radius + (2.5 if current else 0)
                qp.drawEllipse(self.to_screen(*pos[:2]), r, r)

    def _paint_points(self, qp):
        points = self.state.project.points
        over_image = self._imagery or self._raster is not None
        spots = [self.to_screen(p.e, p.n) for p in points]
        taken = [QRectF(c.x() - 8, c.y() - 8, 16, 16) for c in spots]
        labels = []
        for p, c in zip(points, spots):
            color = QColor({ROLE_CONTROL: theme.CONTROL_PIN,
                            ROLE_CHECK: theme.CHECK_PIN}.get(p.role, theme.OFF_PIN))
            r = 10 if p.name == self.highlight_point else 8
            qp.setPen(QPen(QColor("white"), 1.5))
            qp.setBrush(color)
            if p.role == ROLE_CHECK:
                qp.drawRect(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r))
            else:
                qp.drawPolygon(QPolygonF([c + QPointF(0, -r - 1), c + QPointF(r, r - 1),
                                          c + QPointF(-r, r - 1)]))
            labels.append((p.name == self.highlight_point, p.name, c, r))
        # The selected point's label is placed first and drawn last, on top.
        placed = []
        for strong, name, c, r in sorted(labels, key=lambda x: not x[0]):
            size = _tag_size(qp, name)
            w, h = size.width(), size.height()
            choices = [QRectF(c.x() + dx, c.y() + dy, w, h) for dx, dy in
                       ((r + 4, -h / 2), (-r - 4 - w, -h / 2), (-w / 2, -r - 4 - h),
                        (-w / 2, r + 4))]
            box = next((b for b in choices if not any(b.intersects(t) for t in taken)), choices[0])
            taken.append(box)
            placed.append((box, name, strong))
        for box, name, strong in reversed(placed):
            _tag(qp, box, name, over_image, strong)

    def set_locating(self, on: bool) -> None:
        self.locating = on
        self.show_points = not on  # the surveyed points would crowd the local ones
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_cropping(self, on: bool) -> None:
        if on == self.cropping:
            return
        self.cropping = on
        self._box, self.crop_points = None, []
        self.setCursor(Qt.CursorShape.CrossCursor if on or self.locating or self.outlining
                       else Qt.CursorShape.ArrowCursor)
        if on:
            self.setFocus()
        self.update()

    def _paint_export_bounds(self, qp):
        """The outline being drawn, else the one kept with the project."""
        drawing = self.cropping and bool(self.crop_points)
        points = self.crop_points if drawing else tiffexport.outline(
            self.state.project.settings.get("export_bounds"))
        if not points:
            return
        path = QPolygonF([self.to_screen(e, n) for e, n in points])
        snapped = drawing and self._closes(points, self._hover)
        if drawing and self._hover is not None:
            path.append(path[0] if snapped else self._hover)
        qp.setBrush(Qt.BrushStyle.NoBrush)
        for width, color, style in ((3.5, QColor(0, 0, 0, 150), Qt.PenStyle.SolidLine),
                                    (1.8, EXPORT_COLOR, Qt.PenStyle.DashLine)):
            qp.setPen(QPen(color, width, style))
            (qp.drawPolyline if drawing else qp.drawPolygon)(path)
        if drawing:
            qp.setPen(QPen(QColor(0, 0, 0, 180), 1))
            qp.setBrush(EXPORT_COLOR)
            for i, (e, n) in enumerate(points):
                r = 6 if i == 0 and len(points) > 2 else 3.5  # click the first to close
                qp.drawEllipse(self.to_screen(e, n), r, r)
        if snapped:
            self._paint_close(qp, points)

    def _crop_release(self, event) -> None:
        box, pressed, dragged = self._box, self._press, self._dragging
        self._box, self._press, self._dragging = None, None, False
        if pressed is None or event.button() != Qt.MouseButton.LeftButton:
            return
        if box is not None and dragged:  # a rectangle, before any point was clicked
            box = box.normalized()
            if box.width() > CLICK_SLOP and box.height() > CLICK_SLOP:
                west, north = self.to_world(box.topLeft())
                east, south = self.to_world(box.bottomRight())
                self.cropped.emit(tiffexport.outline((west, south, east, north)))
        elif not dragged:  # (a drag after the first point only pans)
            at = event.position()
            if self._closes(self.crop_points, at):
                self._finish_crop()
            elif not (self.crop_points and (self.to_screen(*self.crop_points[-1]) - at)
                      .manhattanLength() <= CLICK_SLOP):
                self.crop_points.append(self.to_world(at))

    def _finish_crop(self) -> None:
        if len(self.crop_points) > 2:
            self.cropped.emit(list(self.crop_points))

    def _paint_local(self, qp):
        for name, e, n, picked in self.local_marks:
            at = self.to_screen(e, n)
            r = 10 if picked else 8
            qp.setBrush(Qt.BrushStyle.NoBrush)
            for width, color in ((4.5, QColor(0, 0, 0, 160)), (2.2, CONTROL_COLOR)):
                qp.setPen(QPen(color, width))
                qp.drawEllipse(at, r, r)
                qp.drawLine(at + QPointF(-r - 5, 0), at + QPointF(r + 5, 0))
                qp.drawLine(at + QPointF(0, -r - 5), at + QPointF(0, r + 5))
            size = _tag_size(qp, name)
            _tag(qp, QRectF(at.x() + r + 3, at.y() - r - size.height(), size.width(),
                            size.height()), name, True, picked)

    def _path(self, feature):
        points, _ = geometry.tessellate(feature, 0.6 / self._scale)
        path = QPainterPath(self.to_screen(*points[0][:2]))
        for v in points[1:]:
            path.lineTo(self.to_screen(*v[:2]))
        return path

    def _stroke(self, qp, path, color, width):
        qp.setBrush(Qt.BrushStyle.NoBrush)
        qp.setPen(QPen(QColor(0, 0, 0, 170), width + 2.5))  # reads over any imagery
        qp.drawPath(path)
        qp.setPen(QPen(color, width))
        qp.drawPath(path)

    def _line_snap(self, pos: QPointF, skip: int | None = None):
        def screen(world):
            out = np.ones((len(world), 3))
            out[:, 0] = (world[:, 0] - self._center[0]) * self._scale + self.width() / 2
            out[:, 1] = (self._center[1] - world[:, 1]) * self._scale + self.height() / 2
            return out
        return line_snap(self.state, (pos.x(), pos.y()), screen, skip)

    def _paint_snap(self, qp):
        if self._snap is None:
            return
        kind, (e, n, _) = self._snap
        kind = "end" if kind == "start" else kind
        at = self.to_screen(e, n)
        qp.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in ((QColor(0, 0, 0, 190), 5), (QColor(MARK), 2.5)):
            qp.setPen(QPen(color, width))
            for cell in geometry.marker(kind):
                qp.drawPolyline(QPolygonF([at + QPointF(x, y) for x, y in cell]))
        text = geometry.SNAP_NAMES[kind]
        _tag(qp, QRectF(at + QPointF(14, 8), _tag_size(qp, text)), text, True)

    def handles(self) -> list:
        """(kind, number, place on screen) for the selected line."""
        i = self.state.selected
        if (not self.linework or i is None or i >= len(self.state.project.features)
                or len(self.state.selection) > 1):
            return []
        f = self.state.project.features[i]
        out = [("point", k, self.to_screen(*v[:2])) for k, v in enumerate(f.vertices)]
        for k, kind in enumerate(geometry.pieces(f)):
            mid = kind if isinstance(kind, list) else geometry.midpoint(f, k, 0.6 / self._scale)
            out.append(("piece", k, self.to_screen(*mid[:2])))
        return out

    def _handle_at(self, pos: QPointF) -> tuple | None:
        near = [(math.hypot(at.x() - pos.x(), at.y() - pos.y()), kind != "point", kind, k)
                for kind, k, at in self.handles()]
        near = [n for n in near if n[0] <= HIT_RADIUS + 1]
        return min(near)[2:] if near else None

    def _paint_features(self, qp):
        project = self.state.project
        for i, f in enumerate(project.features):
            layer = project.layer(f.layer)
            if not project.shown(f):
                continue
            selected = i in self.state.selection
            color = QColor(layer.color)
            if f.kind == KIND_POINT:
                c = self.to_screen(*f.vertices[0][:2])
                for pen in (QPen(QColor(0, 0, 0, 170), 5), QPen(color, 3 if selected else 2)):
                    qp.setPen(pen)
                    qp.drawLine(c + QPointF(-7, 0), c + QPointF(7, 0))
                    qp.drawLine(c + QPointF(0, -7), c + QPointF(0, 7))
                if f.vertices[0][2] is not None:
                    _label(qp, c + QPointF(9, -5),
                           geometry.spot_label(f.vertices[0][2], project.crs.unit))
                continue
            self._stroke(qp, self._path(f), color, 3.5 if selected else 2)
        for e, n, _ in breaklines.crossings(project):
            at = self.to_screen(e, n)
            qp.setPen(QPen(QColor("black"), 1.5))
            qp.setBrush(QColor("#ffcc26"))
            qp.drawPolygon(QPolygonF([at + QPointF(0, -11), at + QPointF(10, 7),
                                      at + QPointF(-10, 7)]))
            qp.setPen(QPen(QColor("black"), 2))
            qp.drawLine(at + QPointF(0, -5), at + QPointF(0, 0))
            qp.drawPoint(at + QPointF(0, 4))
            _label(qp, at + QPointF(12, -5), "Lines Cross")
        for kind, k, at in self.handles():
            picked = kind == "point" and k == self.state.vertex
            qp.setPen(QPen(QColor("black"), 1.5))
            qp.setBrush(QColor("white") if picked or kind == "piece"
                        else QColor(project.layer(project.features[self.state.selected].layer).color))
            if kind == "point":
                r = 7 if picked else 4.5
                qp.drawEllipse(at, r, r)
            else:
                qp.drawRect(QRectF(at.x() - 3, at.y() - 3, 6, 6))
            if picked:
                z = project.features[self.state.selected].vertices[k][2]
                text = f"Point {k + 1}" + ("" if z is None else f"   Z {z:,.2f}")
                size = _tag_size(qp, text)
                _tag(qp, QRectF(at + QPointF(12, -size.height() - 6), size), text, True)
        draft = self.state.draft
        if draft:
            layer = project.layer(self.state.active_layer)
            color = QColor(layer.color if layer else "white")
            mid = self.state.pending_mid
            hover = None
            if self._hover is not None and self.state.drawing:
                hover = (list(self._snap[1]) if self._snap
                         else [*self.to_world(self._hover), None])
            if self.state.tool == KIND_POLYGON:  # open until closed on its first corner
                closing = (self._hover is not None
                           and self._closes([v[:2] for v in draft], self._hover))
                points = [self.to_screen(*v[:2]) for v in draft]
                if self._hover is not None:
                    points.append(points[0] if closing else self._hover)
                qp.setBrush(Qt.BrushStyle.NoBrush)
                for pen in (QPen(QColor(0, 0, 0, 190), 3.5), QPen(color, 2)):
                    qp.setPen(pen)
                    qp.drawPolyline(QPolygonF(points))
                if closing:
                    self._paint_close(qp, [v[:2] for v in draft])
            elif hover is not None and (mid is not None or self.state.tool != TOOL_ARC):
                preview = self.state.draft_feature(hover)
                preview.segments += [mid if mid is not None else
                                     "curve" if self.state.tool == "curve" else None]
                self._stroke(qp, self._path(preview), color, 2)
            elif len(draft) > 1:
                self._stroke(qp, self._path(self.state.draft_feature()), color, 2)
            qp.setPen(QPen(QColor("black"), 1.5))
            qp.setBrush(color)
            for v in draft + ([mid] if mid else []):
                qp.drawEllipse(self.to_screen(*v[:2]), 4.5, 4.5)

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
        size = _tag_size(qp, text)
        _tag(qp, QRectF(QPointF(x, y - 8 - size.height()), size), text, over_image)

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
        self._handle, self._moved = None, False
        if self.cropping:
            if event.button() == Qt.MouseButton.LeftButton and not self.crop_points:
                self._box = QRectF(event.position(), event.position())
            return
        if self.outlining or self.measure:
            return
        if (self.linework and self.state.tool == TOOL_SELECT
                and event.button() == Qt.MouseButton.LeftButton):
            self._handle = self._handle_at(event.position())
        if (self.linework and self.state.drawing and not self.locating
                and event.button() == Qt.MouseButton.LeftButton):
            self._handle = self._draft_at(event.position())
        if (self.show_photos and self.cameras_visible and event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._box = QRectF(event.position(), event.position())

    def mouseMoveEvent(self, event):
        pos = event.position()
        self._hover = pos
        if self._box is not None:
            self._box.setBottomRight(pos)
            if self._press is not None and (pos - self._press).manhattanLength() > CLICK_SLOP:
                self._dragging = True
            self.update()
            return
        had, self._snap = self._snap, None
        if self.linework and self.state.drawing and not self._dragging:
            self._snap = self._line_snap(pos)
        if self._press is not None:
            if (pos - self._press).manhattanLength() > CLICK_SLOP:
                self._dragging = True
            if self._dragging and self._handle and self._handle[0] == "draft":
                self._drag_draft(pos)
            elif self._dragging and self._handle and self.state.current() is not None:
                self._drag_handle(pos)
            elif self._dragging:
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
        if self._dragging or self.state.draft or had != self._snap or self.crop_points or (
                self.measure and self.measure.corners) or (
                self.outlining and self._outline and not self._closed):
            self.update()

    def mouseReleaseEvent(self, event):
        if self.cropping:
            self._crop_release(event)
            self.update()
            return
        if self._box is not None:
            box, self._box, self._press = self._box.normalized(), None, None
            inside = [i for i, p in enumerate(self._positions)
                      if p and box.contains(self.to_screen(*p[:2]))]
            if inside:
                self.photos_boxed.emit(inside)
            self.update()
            return
        click, self._press = not self._dragging, None
        if self._moved:
            self._snap = None
        self._dragging = False
        if self.measure:
            if click and event.button() == Qt.MouseButton.LeftButton and not self._doubled:
                self._measure_click(event.position())
            elif click and event.button() == Qt.MouseButton.RightButton:
                self.measure.finish()
            self._doubled = False
            return
        if self.outlining:
            if click and event.button() == Qt.MouseButton.LeftButton:
                self._outline_click(event.position())
            elif click and event.button() == Qt.MouseButton.RightButton:
                self._close_outline()
            return
        if self._moved:
            if self._handle[0] == "draft":
                self._drop_draft_point(event.position())
            else:
                self._drop_handle(event.position())
            return
        if self._doubled:  # the second half of a double-click
            self._doubled = False
            return
        if event.button() == Qt.MouseButton.RightButton:
            if self.linework and click:
                select = self.state.tool == TOOL_SELECT
                spot = self._handle_at(event.position()) if select else None
                line = self._feature_at(event.position()) if select and not spot else None
                if spot:
                    self.line_menu.emit(*spot, event.globalPosition().toPoint())
                elif line is not None and line in self.state.selection:
                    self.line_menu.emit("lines", line, event.globalPosition().toPoint())
                elif self.state.tool == KIND_POLYGON and self.state.draft:
                    self.state.undo_vertex()  # an outline is closed on its first corner
                else:
                    self.state.finish()
        elif click and event.button() == Qt.MouseButton.LeftButton:
            self._click(event.position(),
                        bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier))

    def _draft_at(self, pos: QPointF) -> tuple | None:
        """The vertex of the line being drawn under the cursor, to drag."""
        for k, v in enumerate(self.state.draft):
            at = self.to_screen(*v[:2])
            if math.hypot(at.x() - pos.x(), at.y() - pos.y()) <= HIT_RADIUS:
                return "draft", k
        return None

    def _draft_place(self, pos: QPointF):
        """Where a dragged vertex goes: onto another line's point, or under the cursor."""
        snap = self._line_snap(pos)
        if snap and snap[0] == "start":
            snap = None
        return snap, (snap[1][:2] if snap else self.to_world(pos))

    def _drag_draft(self, pos: QPointF) -> None:
        k = self._handle[1]
        if k >= len(self.state.draft):
            return
        if not self._moved:
            self._before = list(self.state.draft[k])
            self._moved = True
        self._snap, (e, n) = self._draft_place(pos)
        self.state.draft[k] = [e, n, self.state.draft[k][2]]
        self.update()

    def _drop_draft_point(self, pos: QPointF) -> None:
        k, self._moved = self._handle[1], False
        if k >= len(self.state.draft):
            return
        snap, (e, n) = self._draft_place(pos)
        if snap and snap[1][2] is not None:
            z, ok, source = snap[1][2], True, "line"
        else:
            z, ok = self.state.height_at(e, n)
            source = self.state.height_source()
        if self.state.tool == KIND_POLYGON:  # an outline goes anywhere
            ok, source = True, ""
        if ok:
            self.state.draft[k] = [e, n, z]
            self.state.draft_sources[k] = source if z is not None else ""
            self.state.warn_step(e, n, source)
        else:
            self.state.draft[k] = self._before
            self.state.message.emit("No measured points there, so it wasn't moved.")
        self.state.features_changed.emit()

    def _drag_handle(self, pos: QPointF) -> None:
        kind, k = self._handle
        f = self.state.project.features[self.state.selected]
        if not self._moved:
            if kind == "piece" and not isinstance(geometry.pieces(f)[k], list):
                return  # only an arc's middle can be dragged
            self.state.remember()
            self._moved = True
        self._snap = self._line_snap(pos, skip=self.state.selected)
        e, n = self._snap[1][:2] if self._snap else self.to_world(pos)
        if kind == "point":
            f.vertices[k] = [e, n, f.vertices[k][2]]
        else:
            f.segments[k] = [e, n, f.segments[k][2]]
        self.update()

    def _drop_handle(self, pos: QPointF) -> None:
        """Give the moved point its new elevation, or put it back if there is none there."""
        kind, k = self._handle
        self._moved = False
        snap = self._line_snap(pos, skip=self.state.selected)
        e, n = snap[1][:2] if snap else self.to_world(pos)
        if snap and snap[1][2] is not None:  # the line's own elevation, so they meet
            z, ok, source = snap[1][2], True, "line"
        else:
            z, ok = self.state.height_at(e, n)
            source = self.state.height_source()
        if not ok:
            self.state.message.emit("No measured points there, so it wasn't moved.")
            self.state.undo()
            return
        f = self.state.project.features[self.state.selected]
        if kind == "point":
            geometry.set_vertex(f, k, [e, n, z], source if z is not None else "")
            self.state.vertex = k
        else:
            f.segments[k] = [e, n, z]
        self.state.touch(self.state.features_changed)
        self.state.warn_step(e, n, source)

    def mouseDoubleClickEvent(self, event):
        if self.cropping:
            self._finish_crop()
            return
        if self.outlining or self.locating:
            return
        if self.measure:
            self._doubled = True
            self.measure.finish()
            return
        if self.linework and self.state.drawing and event.button() == Qt.MouseButton.LeftButton:
            self._doubled = True
            self.state.finish()
            return
        for i, p in enumerate(self._positions if self.cameras_visible else ()):
            if p and (self.to_screen(*p[:2]) - event.position()).manhattanLength() <= HIT_RADIUS:
                self.photo_double_clicked.emit(i)
                return

    def leaveEvent(self, event):
        self._hover = self._snap = None
        self.update()

    def keyPressEvent(self, event):
        key = event.key()
        if self.cropping:
            if key == Qt.Key.Key_Escape:
                self.cropped.emit(None)
            elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._finish_crop()
            elif key == Qt.Key.Key_Backspace and self.crop_points:
                self.crop_points.pop()
                self.update()
            return
        if self.measure:
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.measure.finish()
            elif key == Qt.Key.Key_Backspace:
                self.measure.step_back()
            return
        if self.outlining:
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._close_outline()
            elif key == Qt.Key.Key_Backspace and not self._closed and self._outline:
                self._outline.pop()
                self.update()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.state.finish()
        elif key == Qt.Key.Key_Escape:
            self.state.cancel()
        elif key == Qt.Key.Key_Backspace:
            self.state.undo_vertex()
        elif key == Qt.Key.Key_Delete:
            self.state.delete_selected()
        else:
            super().keyPressEvent(event)

    def _click(self, pos: QPointF, ctrl: bool = False):
        if self.locating:
            if self._raster is not None:
                self.located.emit(*self.to_world(pos))
            return
        if self.linework and self.state.drawing:
            if self._extent() is None:
                return
            snap = self._line_snap(pos)
            if snap and snap[0] == "start":
                self.state.close_draft()
                return
            e, n = snap[1][:2] if snap else self.to_world(pos)
            if snap and snap[1][2] is not None:
                z, ok, source = snap[1][2], True, "line"
            else:
                z, ok = self.state.height_at(e, n)
                source = self.state.height_source()
            if self.state.tool == KIND_POLYGON:  # an outline goes anywhere
                ok, source = True, ""
            if ok:
                self.state.add_vertex(e, n, z, source)
            else:
                self.state.message.emit("No measured points there. Zoom in, or pick another spot.")
        elif self.linework and self.state.tool == TOOL_SELECT:
            spot = self._handle_at(pos)
            if ctrl:
                line = self._feature_at(pos)
                if line is not None:
                    self.state.toggle(line)
            elif spot and spot[0] == "point":
                self.state.select(self.state.selected, spot[1])
            elif not spot:
                self.state.select(self._feature_at(pos))
        else:
            if self.show_points:
                for p in self.state.project.points:
                    if (self.to_screen(p.e, p.n) - pos).manhattanLength() <= HIT_RADIUS * 1.5:
                        self.point_clicked.emit(p.name)
                        return
            for i, p in enumerate(self._positions if self.cameras_visible else ()):
                if p and (self.to_screen(*p[:2]) - pos).manhattanLength() <= HIT_RADIUS:
                    self.photo_clicked.emit(i)
                    return

    def _feature_at(self, pos: QPointF) -> int | None:
        best, found = HIT_RADIUS, None
        for i, f in enumerate(self.state.project.features):
            if not self.state.project.shown(f):
                continue
            pts = [self.to_screen(*v[:2])
                   for v in geometry.tessellate(f, 0.6 / self._scale)[0]]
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


def _tag_font(qp: QPainter) -> QFont:
    font = QFont(qp.font())
    font.setPointSizeF(11.5)
    font.setWeight(QFont.Weight.DemiBold)
    return font


def _tag_size(qp: QPainter, text: str) -> QSizeF:
    metrics = QFontMetricsF(_tag_font(qp))
    return QSizeF(metrics.horizontalAdvance(text) + 14, metrics.height() + 4)


def _tag(qp: QPainter, box: QRectF, text: str, over_image: bool, strong: bool = False) -> None:
    """Text in a filled pill.

    White on near-black over imagery (contrast above 10:1 whatever is behind),
    dark green on white over the pale plain map (above 11:1).
    """
    plain = qp.font()
    qp.setFont(_tag_font(qp))
    if over_image:
        back = QColor(14, 28, 20, 220)
        pen = QPen(QColor("white"), 2) if strong else Qt.PenStyle.NoPen
    else:
        back = QColor(theme.ACCENT if strong else theme.CARD)
        pen = QPen(QColor(theme.MARK_EDGE), 2 if strong else 1)
    qp.setPen(pen)
    qp.setBrush(back)
    qp.drawRoundedRect(box, 6, 6)
    qp.setPen(QColor("white") if over_image else QColor(theme.INK))
    qp.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
    qp.setFont(plain)
