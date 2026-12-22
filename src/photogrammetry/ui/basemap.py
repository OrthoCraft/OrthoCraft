"""Esri World Imagery tiles, fetched as they are needed and cached on disk.

Background for orientation only: nothing is measured from it. Esri's terms
ask for the attribution to stay on the map.
"""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, QUrl, Signal
from PySide6.QtGui import QImage
from PySide6.QtNetwork import (QNetworkAccessManager, QNetworkDiskCache, QNetworkReply,
                               QNetworkRequest)

URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/"
       "{z}/{y}/{x}?blankTile=false")
ATTRIBUTION = "Powered by Esri | Esri, Maxar, Earthstar Geographics, GIS User Community"
TILE = 256
MAX_ZOOM = 19


def tile_of(lon: float, lat: float, z: int) -> tuple[float, float]:
    """Web Mercator tile coordinates, with fractions."""
    n = 2 ** z
    lat = max(min(lat, 85.0511), -85.0511)
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return (lon + 180) / 360 * n, y


def corner_of(x: int, y: int, z: int) -> tuple[float, float]:
    """Longitude and latitude of a tile's north-west corner."""
    n = 2 ** z
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return x / n * 360 - 180, lat


class Tiles(QObject):
    loaded = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._net = QNetworkAccessManager(self)
        cache = QNetworkDiskCache(self)
        root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
        cache.setCacheDirectory(str(Path(root) / "basemap"))
        cache.setMaximumCacheSize(300 * 1024 * 1024)
        self._net.setCache(cache)
        self._images: dict = {}  # (z, x, y) -> QImage, or None when there is no tile
        self._pending: set = set()

    def get(self, z: int, x: int, y: int) -> QImage | None:
        """The tile if it has arrived, otherwise it is asked for."""
        key = (z, x, y)
        if key in self._images:
            return self._images[key]
        if key not in self._pending:
            self._pending.add(key)
            request = QNetworkRequest(QUrl(URL.format(z=z, x=x, y=y)))
            request.setHeader(QNetworkRequest.KnownHeaders.UserAgentHeader, "Photogrammetry")
            request.setAttribute(QNetworkRequest.Attribute.CacheLoadControlAttribute,
                                 QNetworkRequest.CacheLoadControl.PreferCache)
            request.setTransferTimeout(10000)
            reply = self._net.get(request)
            reply.finished.connect(lambda: self._done(key, reply))
        return None

    def best(self, z: int, x: int, y: int):
        """(image, source rectangle) for a tile, using a coarser one until it arrives."""
        image = self.get(z, x, y)
        if image is not None:
            return image, (0, 0, TILE, TILE)
        for up in range(1, min(z, 4) + 1):
            image = self._images.get((z - up, x >> up, y >> up))
            if image is None and (z, x, y) in self._images:  # no tile at this level
                image = self.get(z - up, x >> up, y >> up)
            if image is not None:
                size = TILE / 2 ** up
                mask = 2 ** up - 1
                return image, ((x & mask) * size, (y & mask) * size, size, size)
        return None

    def _done(self, key, reply: QNetworkReply) -> None:
        self._pending.discard(key)
        image = QImage()
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if reply.error() == QNetworkReply.NetworkError.NoError:
            image.loadFromData(reply.readAll())
        if not image.isNull():
            self._images[key] = image
        elif status == 404:
            self._images[key] = None
        reply.deleteLater()
        # Offline failures are left unrecorded and tried again on the next repaint
        # caused by the user; repainting here would retry them in a loop.
        if key in self._images:
            self.loaded.emit()
