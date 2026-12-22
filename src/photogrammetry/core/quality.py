"""Find photos that look soft or badly exposed compared with the rest of a flight.

The result is a flag for a person to check; nothing is turned off here.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d

OK, SOFT, DARK, BRIGHT = "OK", "Soft", "Dark", "Bright"

TILE = 256
# Across one sharp P1 flight every photo was within 0.02 of its neighbours, and
# a 1 px Gaussian blur cost 0.05.
SOFT_DROP = 0.035     # below the sharpness of the photos taken around it
NEIGHBOURS = 6        # each side, in capture order
CLIPPED_SHARE = 0.05  # of pixels blown out
CRUSHED_SHARE = 0.20  # of pixels near black


@dataclass
class Measure:
    sharpness: float  # 0 (no detail) to 1
    mean: float       # brightness, 0 to 255
    clipped: float    # share of pixels at the top of the range
    crushed: float    # share at the bottom


def measure(path: str) -> Measure:
    with Image.open(path) as im:
        # JPEGs can be decoded at half size, which is much quicker and still
        # shows blur of a couple of pixels.
        im.draft("L", (im.width // 2, im.height // 2))
        gray = np.asarray(im.convert("L"), np.float32)
    sample = gray[::4, ::4]
    return Measure(sharpness(gray), float(sample.mean()),
                   float((sample >= 250).mean()), float((sample <= 8).mean()))


def sharpness(gray: np.ndarray) -> float:
    """How much edge detail a further blur would remove (after Crete et al.).

    A sharp picture loses a lot, a soft one little, which depends far less on
    what is in the picture than plain edge strength does. Each direction is
    scored apart and the worse one kept, as motion blur has a direction.
    """
    scores = []
    for axis in (0, 1):
        blurred = uniform_filter1d(gray, 9, axis=axis)
        before = np.abs(np.diff(gray, axis=axis))
        lost = np.maximum(before - np.abs(np.diff(blurred, axis=axis)), 0)
        h, w = (s // TILE * TILE for s in before.shape)
        if not h or not w:
            h, w, size = *before.shape, max(before.shape)
        else:
            size = TILE

        def tiles(a):
            return np.add.reduceat(np.add.reduceat(a[:h, :w], range(0, h, size), 0),
                                   range(0, w, size), 1).ravel()

        total, gone = tiles(before), tiles(lost)
        # Blank tiles (water, shadow, sky) say nothing about focus.
        busy = total >= np.percentile(total, 60)
        scores.append(float(np.median(gone[busy] / np.maximum(total[busy], 1e-6))))
    return min(scores)


def judge(measures: list[Measure | None]) -> list[str]:
    """A label for each photo, given in the order they were taken."""
    labels = []
    for i, m in enumerate(measures):
        if m is None:
            labels.append("")
            continue
        around = measures[max(i - NEIGHBOURS, 0):i + NEIGHBOURS + 1]
        usual = median(x.sharpness for x in around if x is not None)
        found = []
        if m.sharpness < usual - SOFT_DROP:
            found.append(SOFT)
        if m.crushed > CRUSHED_SHARE or m.mean < 45:
            found.append(DARK)
        if m.clipped > CLIPPED_SHARE or m.mean > 210:
            found.append(BRIGHT)
        labels.append(", ".join(found) or OK)
    return labels
