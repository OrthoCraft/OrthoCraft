"""Generative fill: LaMa paints over an area from what surrounds it.

What comes out is made up. It is for tidying the picture (a ghost car, a pole),
never for anything that gets measured.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SIDE = 512  # what the model takes


def model_path() -> Path:
    custom = os.environ.get("PHOTOGRAMMETRY_LAMA")
    return (Path(custom) if custom
            else Path(__file__).resolve().parents[3] / "tools" / "lama" / "lama_fp32.onnx")


@lru_cache(maxsize=1)
def _session(path: str):
    try:
        import onnxruntime
    except ImportError as exc:
        raise ValueError("Generative fill needs ONNX Runtime. Install onnxruntime.") from exc
    return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])


def _lama(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(SIDE, SIDE, 3) pixels 0-255 with the masked ones painted in."""
    path = model_path()
    if not path.exists():
        raise ValueError(f"The generative fill model is missing: {path}")
    feed = {"image": (image.transpose(2, 0, 1)[None] / 255).astype(np.float32),
            "mask": mask[None, None].astype(np.float32)}
    return _session(str(path)).run(None, feed)[0][0].transpose(1, 2, 0)


def inpaint(rgb: np.ndarray, hole: np.ndarray, model=_lama) -> np.ndarray:
    """Paint over `hole` in a square-ish (h, w, 3) picture. Other pixels are kept."""
    h, w = hole.shape
    side = max(h, w)
    pad = [(0, side - h), (0, side - w)]
    image = np.pad(rgb, pad + [(0, 0)], mode="symmetric")
    mask = np.pad(hole, pad, mode="symmetric")
    small = np.asarray(Image.fromarray(image).resize((SIDE, SIDE), Image.BOX), np.float32)
    covered = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((SIDE, SIDE),
                                                                             Image.BOX)) > 0
    covered = ndimage.binary_dilation(covered, iterations=2)
    painted = np.clip(model(small, covered), 0, 255).astype(np.uint8)
    large = np.asarray(Image.fromarray(painted).resize((side, side), Image.BICUBIC),
                       np.float32)[:h, :w]
    scale = side / SIDE
    if scale > 1.2:  # enlarged paint is smoother than what is around it
        large = large + _grain(rgb, hole, scale)
    out = rgb.copy()
    out[hole] = np.clip(large[hole] + 0.5, 0, 255).astype(np.uint8)
    return out


def _grain(rgb: np.ndarray, hole: np.ndarray, scale: float, block: int = 48) -> np.ndarray:
    """Fine texture borrowed from the plainest of the surrounding ground."""
    base = rgb.astype(np.float32)
    fine = base - ndimage.gaussian_filter(base, (scale * 0.6, scale * 0.6, 0))
    near = ndimage.distance_transform_edt(~hole)
    rng = np.random.default_rng(0)
    h, w = hole.shape
    out = np.zeros_like(base)
    if h <= block or w <= block:
        return out
    found = []
    for _ in range(600):
        y, x = rng.integers(0, h - block), rng.integers(0, w - block)
        away = near[y:y + block, x:x + block]
        if away.min() > 3 and away.max() < max(4 * block, 0.3 * max(h, w)):
            found.append((np.abs(fine[y:y + block, x:x + block]).mean(), y, x))
    if not found:
        return out
    found.sort()
    plain = found[len(found) // 20: len(found) // 4] or found
    limit = 2.5 * np.median([f[0] for f in plain])
    fine = np.clip(fine, -limit, limit)  # no stray edges or specks
    window = np.outer(np.hanning(block), np.hanning(block))[..., None].astype(np.float32)
    weight = np.zeros((h, w, 1), np.float32)
    step = block // 2
    rows, columns = np.nonzero(hole)
    for top in range(rows.min() - step, rows.max() + 1, step):
        for left in range(columns.min() - step, columns.max() + 1, step):
            _, y, x = plain[rng.integers(len(plain))]
            y0, x0 = max(top, 0), max(left, 0)
            y1, x1 = min(top + block, h), min(left + block, w)
            if y1 <= y0 or x1 <= x0:
                continue
            part = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
            out[y0:y1, x0:x1] += fine[y:y + block, x:x + block][part] * window[part]
            weight[y0:y1, x0:x1] += window[part] ** 2
    return out / np.sqrt(np.maximum(weight, 1e-3))
