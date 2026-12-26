"""Colour correction of a finished orthomosaic.

The sliders change every pixel the same way. Even Out Lighting instead measures
the broad light and dark areas and brings them toward the average, leaving
detail alone. Neither changes the original file.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from osgeo import gdal
from scipy import ndimage

SLIDERS = ("brightness", "contrast", "vibrancy", "saturation", "hue", "warmth")
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)
_STRIP = 512  # rows written at a time


@dataclass
class Adjustments:
    brightness: int = 0  # all from -100 to 100
    contrast: int = 0
    vibrancy: int = 0  # saturation that favours dull colours
    saturation: int = 0
    hue: int = 0
    warmth: int = 0
    even: bool = False
    strength: int = 50  # of the lighting evening, 0 to 100

    @classmethod
    def of(cls, project) -> "Adjustments":
        saved = project.settings.get("color", {})
        return cls(**{k: v for k, v in saved.items() if k in cls.__dataclass_fields__})

    def store(self, project) -> None:
        project.settings["color"] = asdict(self)

    @property
    def changes_nothing(self) -> bool:
        return not any(getattr(self, name) for name in SLIDERS) and not (self.even and self.strength)


class Lighting:
    """How light each part of an image is, measured on a small copy of it."""

    def __init__(self, rgba: np.ndarray, extent):
        self.extent = extent
        valid = (rgba[..., 3] > 0).astype(np.float32)
        light = np.log(rgba[..., :3].astype(np.float32) @ _LUMA + 8)
        sigma = max(rgba.shape[:2]) / 12  # broad areas only, not buildings or trees
        weight = ndimage.gaussian_filter(valid, sigma, mode="constant")
        local = ndimage.gaussian_filter(light * valid, sigma, mode="constant")
        local /= np.maximum(weight, 1e-6)
        mean = float((light * valid).sum() / max(valid.sum(), 1))
        self.offset = np.where(weight > 1e-3, mean - local, 0).astype(np.float32)

    def gain(self, shape, extent, strength: int) -> np.ndarray:
        """Brightness factors for an image of this shape covering extent."""
        height, width = shape
        west, south, east, north = self.extent
        w, s, e, n = extent
        rows, columns = self.offset.shape
        x = ((w + (np.arange(width) + 0.5) * (e - w) / width - west)
             / (east - west) * columns - 0.5)
        y = ((north - (n - (np.arange(height) + 0.5) * (n - s) / height))
             / (north - south) * rows - 0.5)
        # Separable bilinear: along the columns of the measured rows, then down.
        x = np.clip(x, 0, columns - 1.001)
        y = np.clip(y, 0, rows - 1.001)
        i, j = x.astype(int), y.astype(int)
        fx, fy = (x - i).astype(np.float32), (y - j).astype(np.float32)[:, None]
        along = self.offset[:, i] * (1 - fx) + self.offset[:, i + 1] * fx
        offset = along[j] * (1 - fy) + along[j + 1] * fy
        return np.exp(np.clip(offset * (strength / 100), -0.35, 0.35))


def adjust(rgba: np.ndarray, extent, a: Adjustments, lighting: Lighting | None) -> np.ndarray:
    """A corrected copy of an (h, w, 4) image covering extent."""
    if a.changes_nothing:
        return rgba
    rgb = rgba[..., :3].astype(np.float32)
    if a.even and a.strength and lighting:
        rgb *= lighting.gain(rgb.shape[:2], extent, a.strength)[..., None]
    if a.warmth:
        rgb *= np.array([1 + 0.0015 * a.warmth, 1, 1 - 0.0015 * a.warmth], np.float32)
    if a.contrast:
        rgb = (rgb - 128) * (1 + a.contrast / 200) + 128
    if a.brightness:  # a gamma curve, so black and white stay where they are
        rgb = 255 * (np.clip(rgb, 0, 255) / 255) ** np.float32(2 ** (-a.brightness / 100))
    if a.saturation or a.vibrancy:
        grey = (rgb @ _LUMA)[..., None]
        amount = 1 + a.saturation / 100
        if a.vibrancy:
            strong = (rgb.max(-1) - rgb.min(-1)) / np.maximum(rgb.max(-1), 1)
            amount = amount + (a.vibrancy / 100) * (1 - np.clip(strong, 0, 1))[..., None]
        rgb = grey + (rgb - grey) * np.maximum(amount, 0)
    if a.hue:  # turn colours about the grey axis; the slider's ends are 60 degrees
        turn = np.radians(a.hue * 0.6)
        c, s = np.cos(turn), np.sin(turn)
        k = (1 - c) / 3
        r = s / np.sqrt(3)
        matrix = np.array([[c + k, k - r, k + r], [k + r, c + k, k - r], [k - r, k + r, c + k]],
                          np.float32)
        rgb = rgb @ matrix.T
    out = rgba.copy()
    out[..., :3] = np.clip(rgb + 0.5, 0, 255)
    return out


def export(source: str | Path, target: str | Path, a: Adjustments, lighting: Lighting | None,
           progress) -> None:
    """Write a corrected copy of the GeoTIFF, with its world file."""
    source, target = Path(source), Path(target)
    if target.exists() and source.resolve() == target.resolve():
        raise ValueError("Choose a different name, so the original is kept.")
    read = gdal.Open(str(source))
    if read.RasterCount < 3 or read.GetRasterBand(1).DataType != gdal.GDT_Byte:
        raise ValueError("Color correction needs an 8-bit color GeoTIFF.")
    width, height, bands = read.RasterXSize, read.RasterYSize, min(read.RasterCount, 4)
    gt = read.GetGeoTransform()
    unfinished = target.with_name(target.stem + ".new.tif")
    gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")
    options = ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2", "NUM_THREADS=ALL_CPUS",
               "BIGTIFF=IF_SAFER", "PHOTOMETRIC=RGB", "TFW=YES"]
    out = gdal.GetDriverByName("GTiff").Create(str(unfinished), width, height, bands, gdal.GDT_Byte,
                                              options + (["ALPHA=YES"] if bands == 4 else []))
    try:
        out.SetGeoTransform(gt)
        out.SetProjection(read.GetProjection())
        for top in range(0, height, _STRIP):
            rows = min(_STRIP, height - top)
            strip = np.full((rows, width, 4), 255, np.uint8)
            for i in range(bands):
                strip[..., i] = read.GetRasterBand(i + 1).ReadAsArray(0, top, width, rows)
            extent = (gt[0], gt[3] + (top + rows) * gt[5], gt[0] + width * gt[1],
                      gt[3] + top * gt[5])
            done = adjust(strip, extent, a, lighting)
            for i in range(bands):
                out.GetRasterBand(i + 1).WriteArray(done[..., i], 0, top)
            progress(0.75 * (top + rows) / height, "Saving the adjusted orthomosaic")
        levels = [2 ** i for i in range(1, 9) if max(width, height) / 2 ** i >= 256]
        if levels:
            out.BuildOverviews("AVERAGE", levels)
        progress(1.0, "Saving the adjusted orthomosaic")
        out = None
        try:
            os.replace(unfinished, target)
        except PermissionError as exc:
            raise ValueError(f"{target.name} is open in another program. Close it and save "
                             "again.") from exc
        os.replace(unfinished.with_suffix(".tfw"), target.with_suffix(".tfw"))
    finally:
        out = read = None
        for left in (unfinished, unfinished.with_suffix(".tfw")):
            left.unlink(missing_ok=True)
