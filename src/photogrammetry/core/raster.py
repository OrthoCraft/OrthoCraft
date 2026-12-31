"""Windowed reads from orthomosaic and DSM GeoTIFFs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from osgeo import gdal, osr

from . import georef

gdal.UseExceptions()


class Raster:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._ds = gdal.Open(self.path)
        gt = self._ds.GetGeoTransform(can_return_null=True)
        if gt is None:
            raise ValueError(f"{Path(path).name} has no georeferencing")
        if gt[2] or gt[4] or gt[1] <= 0 or gt[5] >= 0:
            raise ValueError(f"{Path(path).name} is rotated or flipped; only north-up rasters are supported")
        self.gt = gt
        self.width, self.height = self._ds.RasterXSize, self._ds.RasterYSize
        self.is_elevation = self._ds.RasterCount < 3
        self.nodata = self._ds.GetRasterBand(1).GetNoDataValue()
        self.bounds = (gt[0], gt[3] + self.height * gt[5], gt[0] + self.width * gt[1], gt[3])
        self._range: tuple[float, float] | None = None

    @property
    def epsg(self) -> int | None:
        srs = self._ds.GetSpatialRef()
        if srs and srs.IsCompound():
            srs = srs.Clone()
            srs.StripVertical()
        code = srs.GetAuthorityCode(None) if srs else None
        return int(code) if code else None

    def _window(self, bounds, max_px):
        """Whole-pixel source window covering bounds, plus its exact extent."""
        w, s, e, n = bounds
        gt = self.gt
        x0 = max(0, math.floor((w - gt[0]) / gt[1]))
        x1 = min(self.width, math.ceil((e - gt[0]) / gt[1]))
        y0 = max(0, math.floor((n - gt[3]) / gt[5]))
        y1 = min(self.height, math.ceil((s - gt[3]) / gt[5]))
        if x1 <= x0 or y1 <= y0:
            return None
        xs, ys = x1 - x0, y1 - y0
        scale = min(1.0, max_px / max(xs, ys))
        out = max(1, round(xs * scale)), max(1, round(ys * scale))
        extent = (gt[0] + x0 * gt[1], gt[3] + y1 * gt[5], gt[0] + x1 * gt[1], gt[3] + y0 * gt[5])
        return (x0, y0, xs, ys), out, extent

    def read_block(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        """Band 1 at full detail, from a window in pixels, with NaN for nodata."""
        a = self._ds.GetRasterBand(1).ReadAsArray(x, y, width, height).astype(np.float32)
        if self.nodata is not None:
            a[a == np.float32(self.nodata)] = np.nan
        return a

    def read_values(self, max_px: int, bounds=None):
        """Band 1 as float32 with NaN for nodata, plus its extent."""
        win = self._window(bounds or self.bounds, max_px)
        if win is None:
            return None
        src, out, extent = win
        a = self._ds.GetRasterBand(1).ReadAsArray(*src, *out).astype(np.float32)
        if self.nodata is not None:
            a[a == np.float32(self.nodata)] = np.nan
        return a, extent

    def read_rgba(self, max_px: int, bounds=None):
        """An (h, w, 4) uint8 image and its extent, or None if off the raster."""
        if self.is_elevation:
            got = self.read_values(max_px, bounds)
            return None if got is None else (self._shade(*got), got[1])
        win = self._window(bounds or self.bounds, max_px)
        if win is None:
            return None
        src, out, extent = win
        rgba = np.empty((out[1], out[0], 4), np.uint8)
        for i in range(3):
            band = self._ds.GetRasterBand(i + 1)
            a = band.ReadAsArray(*src, *out, resample_alg=gdal.GRIORA_Bilinear)
            if a.dtype != np.uint8:
                a = (a / 257).clip(0, 255).astype(np.uint8)
            rgba[..., i] = a
        if self._ds.RasterCount >= 4:
            rgba[..., 3] = np.where(self._ds.GetRasterBand(4).ReadAsArray(*src, *out) > 0, 255, 0)
        else:
            rgba[..., 3] = self._ds.GetRasterBand(1).GetMaskBand().ReadAsArray(*src, *out)
        return rgba, extent

    def elevation_range(self) -> tuple[float, float]:
        if self._range is None:
            a, _ = self.read_values(1024)
            lo, hi = np.nanpercentile(a, (1, 99))
            self._range = float(lo), float(max(hi, lo + 1e-6))
        return self._range

    def _shade(self, a: np.ndarray, extent) -> np.ndarray:
        """Elevation tint (one hue, dark to light) multiplied by a hillshade."""
        lo, hi = self.elevation_range()
        t = np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1)[..., None]
        low, high = np.array([28, 92, 51.0]), np.array([229, 244, 231.0])
        rgb = low + (high - low) * t
        if min(a.shape) > 1:
            cell = (extent[2] - extent[0]) / a.shape[1]
            dy, dx = np.gradient(np.nan_to_num(a, nan=lo), cell)
            # Light from the north-west at 45 degrees; rows run north to south.
            shade = (1 + (dx + dy) * 0.7) / np.sqrt(1 + dx**2 + dy**2) / math.sqrt(2)
            rgb = rgb * np.clip(0.45 + 0.78 * shade, 0.35, 1.1)[..., None]
        out = np.empty(a.shape + (4,), np.uint8)
        out[..., :3] = rgb.clip(0, 255)
        out[..., 3] = np.where(np.isnan(a), 0, 255)
        return out

    def sample(self, e: float, n: float) -> float | None:
        """Bilinear elevation at a point, or None off the surface."""
        px = (e - self.gt[0]) / self.gt[1] - 0.5
        py = (n - self.gt[3]) / self.gt[5] - 0.5
        if not (-0.5 <= px <= self.width - 0.5 and -0.5 <= py <= self.height - 0.5):
            return None
        x0 = min(max(int(math.floor(px)), 0), max(self.width - 2, 0))
        y0 = min(max(int(math.floor(py)), 0), max(self.height - 2, 0))
        a = self._ds.GetRasterBand(1).ReadAsArray(
            x0, y0, min(2, self.width), min(2, self.height)).astype(float)
        if self.nodata is not None and (a == self.nodata).any() or np.isnan(a).any():
            return None
        if a.shape != (2, 2):
            return float(a[0, 0])
        fx, fy = min(max(px - x0, 0), 1), min(max(py - y0, 0), 1)
        return float((a[0, 0] * (1 - fx) + a[0, 1] * fx) * (1 - fy)
                     + (a[1, 0] * (1 - fx) + a[1, 1] * fx) * fy)


def write_geotiff(path, array: np.ndarray, west: float, north: float, cell: float,
                  epsg: int | str | None, nodata: float | None = None) -> None:
    """Write (h, w) or (h, w, bands) as a tiled, compressed GeoTIFF with overviews."""
    bands = array[..., None] if array.ndim == 2 else array
    kind = gdal.GDT_Byte if array.dtype == np.uint8 else gdal.GDT_Float32
    h, w, count = bands.shape
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), w, h, count, kind, ["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER"])
    ds.SetGeoTransform((west, cell, 0, north, 0, -cell))
    if epsg:
        srs = georef.reference(epsg)  # a code, or a WKT
        ds.SetProjection(srs.ExportToWkt())
    for i in range(count):
        band = ds.GetRasterBand(i + 1)
        if nodata is not None:
            band.SetNoDataValue(nodata)
        band.WriteArray(bands[..., i])
    ds.BuildOverviews("AVERAGE", [2, 4, 8, 16])
    ds = None
