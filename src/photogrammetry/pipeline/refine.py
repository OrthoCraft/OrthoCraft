"""Sharpen tie points to a fraction of a pixel.

The matcher finds a feature in each photo separately, to about a pixel. Here the
clearest view of each tie point is taken as the pattern, turned and scaled to
how each other photo sees that spot, and slid until the pictures line up.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

from .. import native
from ..core import adjust as ba

HALF = 10  # the pattern is (2 * HALF + 1) pixels square
FURTHEST = 3.0  # a match that wants to move further than this is not trusted
ALIKE = 0.85  # correlation needed after alignment
SIGMA = 0.45  # pixels: how far a sharpened observation is trusted
_WORKERS = min(8, os.cpu_count() or 4)  # mostly reading photos
_ITERATIONS, _STILL = 10, 0.02  # stop once nothing moves more than this
_gpu = native.aligner()


def _load(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def _sample(image: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Brightness at (..., 2) pixel positions; pixel centres are at half numbers."""
    return ndimage.map_coordinates(image, [at[..., 1] - 0.5, at[..., 0] - 0.5], order=1,
                                   mode="nearest", output=np.float32)


def _normal(patches: np.ndarray):
    patches = patches - patches.mean(1, keepdims=True)
    size = np.linalg.norm(patches, axis=1, keepdims=True)
    return patches / np.maximum(size, 1e-6), size[:, 0]


def _shapes(block: ba.Block, ref: np.ndarray, other: np.ndarray) -> np.ndarray:
    """2x2 maps from offsets around the reference pixel to offsets in the other photo."""
    cam_r, cam_o = block.obs_cam[ref], block.obs_cam[other]
    height = block.X[block.obs_point[ref], 2]
    lens_r, lens_o = block.lens[block.group[cam_r]], block.lens[block.group[cam_o]]
    shapes = np.empty((len(ref), 2, 2))
    for axis in range(2):
        ends = []
        for side in (-8.0, 8.0):
            pixel = block.obs_xy[ref].copy()
            pixel[:, axis] += side
            ideal = ba.undistort(lens_r, pixel)
            ray = np.einsum("nji,nj->ni", block.R[cam_r],
                            np.column_stack([ideal, np.ones(len(ref))]))
            reach = (height - block.C[cam_r, 2]) / np.minimum(ray[:, 2], -1e-3)
            ground = block.C[cam_r] + ray * reach[:, None]
            ends.append(ba.see(block.R[cam_o], block.C[cam_o], lens_o, ground)[0])
        shapes[:, :, axis] = (ends[1] - ends[0]) / 16
    return shapes


def _align(image, patterns, start, shape, offsets):
    """Shift each pattern over the image until it fits. Returns (shift, likeness)."""
    global _gpu
    if _gpu is not None:
        try:
            return _gpu(image, patterns, start, shape, offsets, _ITERATIONS, FURTHEST + 1, _STILL)
        except RuntimeError as exc:  # e.g. the card's memory is taken; carry on without it
            print(f"Sharpening on the processor instead: {exc}", file=sys.stderr)
            _gpu = None
    at = start[:, None, :] + np.einsum("nij,kj->nki", shape, offsets)
    shift = np.zeros((len(start), 2))
    for _ in range(_ITERATIONS):
        here = at + shift[:, None, :]
        value, size = _normal(_sample(image, here))
        slope = np.stack([(_sample(image, here + d) - _sample(image, here - d))
                          for d in (np.array([0.5, 0.0]), np.array([0.0, 0.5]))], axis=2)
        slope -= slope.mean(1, keepdims=True)
        slope /= np.maximum(size, 1e-6)[:, None, None]
        H = np.einsum("nki,nkj->nij", slope, slope) + np.eye(2) * 1e-9
        g = np.einsum("nki,nk->ni", slope, value - patterns)
        step = -np.linalg.solve(H, g[..., None])[..., 0]
        step = np.clip(step, -1.0, 1.0)
        shift = np.clip(shift + step, -FURTHEST - 1, FURTHEST + 1)
        if np.abs(step).max() < _STILL:
            break
    value, _ = _normal(_sample(image, at + shift[:, None, :]))
    return shift, (value * patterns).sum(1)


def sharpen(paths: list[str], block: ba.Block, progress) -> tuple[np.ndarray, np.ndarray]:
    """New pixel positions for the tie observations, and which ones were sharpened."""
    xy = block.obs_xy.copy()
    done = np.zeros(len(xy), bool)
    tie = np.flatnonzero(~np.isin(block.obs_point, block.held_point))
    if not len(tie):
        return xy, done
    # The reference is the view nearest the middle of its photo.
    cam = block.obs_cam[tie]
    off_centre = np.linalg.norm(xy[tie] - block.lens[block.group[cam], 2:4], axis=1)
    order = tie[np.lexsort((off_centre, block.obs_point[tie]))]
    first = np.r_[True, block.obs_point[order][1:] != block.obs_point[order][:-1]]
    ref_of = np.zeros(len(block.X), int)
    ref_of[block.obs_point[order[first]]] = order[first]
    refs, others = order[first], order[~first]

    offsets = np.stack(np.meshgrid(np.arange(-HALF, HALF + 1), np.arange(-HALF, HALF + 1)),
                       axis=-1).reshape(-1, 2).astype(float)
    patterns = np.zeros((len(block.X), len(offsets)), np.float32)
    textured = np.zeros(len(block.X), bool)

    def cut(camera):
        mine = refs[block.obs_cam[refs] == camera]
        image = _load(paths[camera])
        value, size = _normal(_sample(image, xy[mine][:, None, :] + offsets[None]))
        patterns[block.obs_point[mine]] = value
        textured[block.obs_point[mine]] = size > 5 * np.sqrt(len(offsets))

    def fit(camera):
        mine = others[block.obs_cam[others] == camera]
        mine = mine[textured[block.obs_point[mine]]]
        if not len(mine):
            return
        image = _load(paths[camera])
        for start in range(0, len(mine), 2000):
            part = mine[start:start + 2000]
            ref = ref_of[block.obs_point[part]]
            shift, alike = _align(image, patterns[block.obs_point[part]], block.obs_xy[part],
                                  _shapes(block, ref, part), offsets)
            good = (alike >= ALIKE) & (np.linalg.norm(shift, axis=1) <= FURTHEST)
            xy[part[good]] += shift[good]
            done[part[good]] = True

    with ThreadPoolExecutor(_WORKERS) as pool:
        for step, (work, share) in enumerate(((cut, refs), (fit, others))):
            cameras = np.unique(block.obs_cam[share])
            for i, _ in enumerate(pool.map(work, cameras)):
                progress((step + (i + 1) / len(cameras)) / 2,
                         f"Sharpening tie points: {i + 1} of {len(cameras)} photos")
    sharpened = np.zeros(len(block.X), bool)
    sharpened[block.obs_point[done]] = True
    done[refs[sharpened[block.obs_point[refs]]]] = True  # the pattern itself
    return xy, done
