"""One photo for each car, shrub or tree, so the joins between photos run around them.

Blending several photos over something that stands up (or moved) shows it twice or smeared.
Things smaller than a building that rise above the ground around them are found in the
surface, and each is drawn from the single photo that sees it best.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

RISE = 0.4  # metres above the ground around it
SMALLEST, LARGEST = 0.5, 25.0  # square metres; anything larger is a roof, building or terrain
ACROSS = 30.0  # metres: wider than the things looked for, and most buildings
LEVEL = 0.15  # metres: heights this close over a short step are one surface
JOINED = 0.15  # the share of its rim that may run level into something else
GROW = 0.25  # metres of surroundings that go with each thing
FEATHER = 0.12  # metres over which its photo hands back to the others
_SHRINK = 4  # the ground around is worked out on every fourth node


def _joined(ground: np.ndarray, labels: np.ndarray, count: int, step: int) -> np.ndarray:
    """For each thing, the share of its rim where the surface carries on level. A car stands
    free; a corner of a roof runs straight on into the rest of the roof."""
    level, rim = np.zeros(count + 1), np.zeros(count + 1)
    for axis in (0, 1):
        for way in (slice(None, None), slice(None, None, -1)):
            flip = (way, slice(None)) if axis == 0 else (slice(None), way)
            a, h = labels[flip], ground[flip]
            near = [slice(None), slice(None)]
            far = [slice(None), slice(None)]
            near[axis], far[axis] = slice(None, -step), slice(step, None)
            near, far = tuple(near), tuple(far)
            edge = (a[near] > 0) & (a[far] == 0)
            own = a[near][edge]
            rim += np.bincount(own, minlength=count + 1)
            level += np.bincount(own, np.abs(h[near][edge] - h[far][edge]) < LEVEL,
                                 minlength=count + 1)
    return level / np.maximum(rim, 1)


class Objects:
    def __init__(self, ground: np.ndarray, trusted: np.ndarray, spacing: float):
        """ground: heights in metres at nodes spacing metres apart."""
        size = max(int(round(ACROSS / (_SHRINK * spacing))), 3) | 1
        bare = ndimage.grey_opening(ground[::_SHRINK, ::_SHRINK], size=(size, size))
        bare = np.repeat(np.repeat(bare, _SHRINK, 0), _SHRINK, 1)[:ground.shape[0],
                                                                 :ground.shape[1]]
        labels, count = ndimage.label((ground - bare > RISE) & trusted)
        area = np.bincount(labels.ravel(), minlength=count + 1) * spacing ** 2
        wanted = (area >= SMALLEST) & (area <= LARGEST)
        wanted &= _joined(ground, labels, count, max(int(round(0.1 / spacing)), 1)) <= JOINED
        wanted[0] = False
        number = np.zeros(count + 1, np.int32)
        number[wanted] = np.arange(1, wanted.sum() + 1)
        labels = number[labels]
        self.count = int(wanted.sum())
        self._labels, self._spacing = labels, spacing
        grow = 2 * max(int(round(GROW / spacing)), 1) + 1
        self._share(ndimage.grey_dilation(labels, size=(grow, grow)))

    def trim(self, leafy: np.ndarray) -> None:
        """Take the surroundings back from things that are not plants.

        A frond hangs out over the ground, so what is around it must come from its photo. Around
        a car the same photo shows the car's side, laid out on the ground beside it."""
        plant = np.zeros(self.count + 1, bool)
        number = np.bincount(self._labels.ravel(), minlength=self.count + 1)
        green = np.bincount(self._labels.ravel(), leafy.ravel(), minlength=self.count + 1)
        plant[1:] = green[1:] > 0.3 * number[1:]
        inside = np.where(ndimage.binary_erosion(self._labels > 0), self._labels, 0)
        self._share(np.where(plant[self.owner], self._grown, inside))

    def _share(self, grown: np.ndarray) -> None:
        self._grown, spacing = grown, self._spacing
        sigma = max(FEATHER / spacing, 0.8)
        self.alpha = ndimage.gaussian_filter((grown > 0).astype(np.float32), sigma)
        self.alpha[self.alpha < 0.02] = 0
        reach = 2 * int(np.ceil(2.5 * sigma)) + 1
        self.owner = ndimage.grey_dilation(grown, size=(reach, reach))
        self.owner[self.alpha == 0] = 0
        self.size = np.bincount(self.owner.ravel(), minlength=self.count + 1)
        self.best = np.full(self.count + 1, -np.inf)
        self.photo = np.full(self.count + 1, -1)

    def offer(self, photo: int, window, score: np.ndarray, seen: np.ndarray) -> None:
        """Consider a photo's view (scores higher for better) for everything in its window."""
        owner = self.owner[window][seen]
        number = np.bincount(owner, minlength=self.count + 1)
        total = np.bincount(owner, score[seen], minlength=self.count + 1)
        mean = total / np.maximum(number, 1)
        # Only a photo with all of a thing in the frame can draw it alone.
        take = (number == self.size) & (number > 0) & (mean > self.best)
        take[0] = False
        self.best[take], self.photo[take] = mean[take], photo

    def weigh(self, photo: int, window, weight: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """A photo's blending weights, giving each thing to its own photo."""
        owner = self.owner[window]
        chosen = self.photo[owner]
        alpha = np.where(chosen >= 0, self.alpha[window], 0)
        return (weight * (1 - alpha) + np.where((chosen == photo) & seen, alpha, 0)).astype(
            np.float32)
