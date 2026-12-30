"""What to hold against each photo at each place of the orthomosaic.

The photo looking most nearly straight down is usually the one to draw. Not where something
drove past, where a roof or solar panel glared, or where the picture is burnt out: there the
photo disagrees with the others that see the same spot. Every place is therefore looked at in
small copies of all its photos first. Trees are found on the way. Their surface is so bumpy
that a picture draped on it curls, so they get a smoother one.
"""

from __future__ import annotations

import os
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import roofedges

SMALL = 8  # photos are compared at an eighth of their size
SMOOTH = 0.5  # metres over which the height of trees is evened out
EDGE_SMOOTH = 1.5  # the same where few photos see them, at the edge of the site
MOST = 48  # photos compared at one place
TALL = 0.7  # metres above the ground around it before something beside a roof can be a tree
BESIDE = 1.5  # metres from a roof that this applies
PALE = 150  # darkest colour channel of what counts as a white roof
NEAR_ROOF = 0.3  # held against a photo just beside what it cannot see
_TILE = 512  # nodes square worked out at a time
_AROUND = 4.7  # metres looked at beyond each tile
_WORKERS = 4
_LEVELS = 100  # penalties are kept as whole hundredths


class SmallPhotos:
    """Small copies of the photos, in a temporary file."""

    def __init__(self, cameras, folder: Path, progress):
        def read(camera):
            with Image.open(camera[0]) as image:
                full = image.width
                image.draft("RGB", (image.width // SMALL, image.height // SMALL))
                small = image.convert("RGB")
                wanted = image.width if image.width <= full // SMALL + 1 else full // SMALL
                if small.width != wanted:  # not a JPEG, so it came in full size
                    small = small.resize((wanted, round(small.height * wanted / small.width)))
                return np.asarray(small), full

        handle, name = tempfile.mkstemp(".tmp", "mosaic_small", folder)
        self.path = Path(name)
        self.at = []
        start = 0
        with os.fdopen(handle, "wb") as file, ThreadPoolExecutor(8) as pool:
            for done, (small, full) in enumerate(pool.map(read, cameras)):
                file.write(small.tobytes())
                self.at.append((start, small.shape, small.shape[1] / full))
                start += small.size
                progress((done + 1) / len(cameras))
        self.data = np.memmap(self.path, np.uint8, "r")

    def __getitem__(self, i: int):
        start, shape, scale = self.at[i]
        return self.data[start:start + shape[0] * shape[1] * 3].reshape(shape), scale

    def close(self) -> None:
        self.data = None
        try:
            self.path.unlink(missing_ok=True)
        except PermissionError:  # still mapped after a failure; removed on the next run
            pass


def fill_pits(ground: np.ndarray, spacing: float) -> np.ndarray:
    """Heights without small pits. A blank white roof leaves holes in the dense cloud, and a
    hole is drawn from what lies below and beside the roof. The gap between two parked cars
    is longer, and open at its ends, so it stays."""
    size = max(int(round(1.2 / spacing)), 3) | 1
    filled = ndimage.grey_closing(ground, size=(size, size))
    labels, count = ndimage.label(filled - ground > 0.4)
    out = ground.copy()
    for number, box in enumerate(ndimage.find_objects(labels), 1):
        if (box[0].stop - box[0].start) * (box[1].stop - box[1].start) * spacing ** 2 > 4:
            continue
        near = tuple(slice(max(part.start - 3, 0), part.stop + 3) for part in box)
        pit = labels[near] == number
        ring = ndimage.binary_dilation(pit, iterations=3) & ~ndimage.binary_dilation(pit)
        if pit.sum() * spacing ** 2 > 1 or not ring.any():
            continue
        level = float(np.median(ground[near][ring]))
        if (ground[near][ring] > level - 0.3).mean() > 0.95 and np.median(ground[near][pit]) < level - 0.3:
            pit = ndimage.binary_dilation(pit)
            out[near][pit] = level
    return out


def _spread(mask: np.ndarray, nodes: float) -> np.ndarray:
    """The mask and everything within so many nodes of it."""
    return ndimage.distance_transform_edt(~mask) < nodes if mask.any() else mask


def _middle(stack: np.ndarray) -> np.ndarray:
    """The median over the first axis, leaving out what is not a number (0 if nothing is left)."""
    ordered = np.sort(stack, axis=0)
    count = np.isfinite(ordered).sum(0)

    def pick(k):
        return np.take_along_axis(ordered, np.maximum(k, 0)[None], 0)[0]

    return np.nan_to_num((pick((count - 1) // 2) + pick(count // 2)) / 2)


def _greenness(colour: np.ndarray) -> np.ndarray:
    return (2 * colour[..., 1] - colour[..., 0] - colour[..., 2]) / (colour.sum(-1) + 1)


class _Stack:
    """The photos of one tile, one layer each, and the arithmetic over all of them. The graphics
    card has the same three steps (native.Stack)."""

    def __init__(self, colour, burnt, sees, behind, close):
        self.colour, self.burnt, self.sees = colour, burnt, sees
        self.behind, self.close = behind, close

    def first(self, sigma: float):
        """(the usual colour at each node, how many photos see it clearly, whether too few do,
        whether most agree with the usual colour, whether another shows it less burnt)."""
        colour, burnt, sees = self.colour, self.burnt, self.sees
        clear = sees & ~self.close & np.isfinite(colour[..., 0])
        few = clear.sum(0) < 3
        good = np.where(few, sees, clear)
        usual = _middle(np.where(good[..., None], colour, np.nan))
        # A white roof is better judged by the photos in which it is not burnt out. A white car
        # that moved is burnt out in some photos too, but what the others show there is dark.
        fair = clear & (burnt < 0.5)
        fine = _middle(np.where(fair[..., None], colour, np.nan))
        pale = (fair.sum(0) >= 3) & (fine.min(-1) > PALE)
        usual = np.where(pale[..., None], fine, usual)
        good = np.where(pale, fair, good)
        with np.errstate(invalid="ignore"):
            self.differ = np.abs(np.log(colour + 12) - np.log(usual + 12)).max(-1)
            agree = (np.where(good, self.differ < 0.18, False).sum(0)
                     >= np.maximum(0.5 * good.sum(0), 2))
        self.spared = ndimage.gaussian_filter(burnt, (0, sigma, sigma))
        unburnt = pale & (np.where(clear, self.spared, 1).min(0) < 0.1)
        self.few, self.agree, self.unburnt = few, agree, unburnt
        return usual, clear.sum(0).astype(np.float32), few, agree, unburnt

    def second(self, size: int, near_tree, level):
        """(where each photo shows leaves near a tree, where it looks wrong)."""
        leaves, odd = [], []
        for k in range(len(self.colour)):
            # A frond past the surface's edge lands elsewhere in each photo; it did not move.
            leaf = np.nan_to_num(_greenness(self.colour[k])) > 0.05
            leaf = ndimage.uniform_filter(leaf.astype(np.float32), size) > 0.3
            leaf &= near_tree
            away = np.nan_to_num(self.differ[k], nan=0.0)
            leaves.append(leaf)
            odd.append((away > 0.3) & self.agree & level & self.sees[k])
        self.leaf = leaves
        return leaves, odd

    def third(self, sigma: float, wide: float, odd, calm, level, tree, cars, rise):
        """How much less each photo counts at each node, in hundredths."""
        against = []
        for k in range(len(self.colour)):
            leaf, behind = self.leaf[k], self.behind[k]
            away = np.nan_to_num(self.differ[k], nan=0.0)
            doubt = ndimage.gaussian_filter(np.where(calm & ~leaf, np.minimum(away, 1), 0), sigma)
            # A passing car leaves lumps in the surface. A photo that matches the others at
            # such a spot does see it.
            same = self.agree & ~self.few & ~tree & (rise < 0.5) & (ndimage.uniform_filter(
                np.nan_to_num(self.differ[k], nan=1.0), 5) < 0.12)
            shut = ((1 - NEAR_ROOF) * behind + NEAR_ROOF * self.close[k]) * ~same
            if tree.any():
                shut = np.where(tree, 0.6 * ndimage.gaussian_filter(shut, wide), shut)
            total = shut + 0.9 * odd[k] + 0.5 * np.maximum(doubt - 0.06, 0)
            total += np.where(level & self.unburnt, 0.4 * np.maximum(self.spared[k] - 0.2, 0), 0)
            # A whole car is drawn from one photo: the one most nearly above it that sees it. A
            # reflection in its windows is no reason to take another, but a lump left in the
            # surface by a passing car must not bring that car back.
            total = np.where(cars, behind + 0.9 * (odd[k] & (rise < 0.6)), total)
            against.append(np.clip(total * _LEVELS + 0.5, 0, 255).astype(np.uint8))
        return against


class Choice:
    """After look(): ground (smoother under trees), tree (0 to 1), and against(photo, window)."""

    def __init__(self, ground: np.ndarray, trusted: np.ndarray, spacing: float, owner: np.ndarray):
        """owner: which car, shrub or other thing each node belongs to, 0 for none."""
        self.spacing, self.owner, self.trusted = spacing, owner, trusted
        self.rough, self.ground = ground, ground.copy()
        self.tree = np.zeros(ground.shape, np.float32)
        self.green = np.zeros(ground.shape, bool)
        self._kept: dict[int, list] = {}
        s = spacing
        self._soft = ndimage.gaussian_filter(ground, SMOOTH / s)
        self._softer = ndimage.gaussian_filter(ground, EDGE_SMOOTH / s)
        self._bumpy = np.sqrt(ndimage.gaussian_filter((ground - self._soft) ** 2, 0.35 / s))
        self._uneven = ndimage.gaussian_filter(
            np.abs(ground - ndimage.gaussian_filter(ground, 0.15 / s)), 0.15 / s)
        low = ndimage.minimum_filter(ground[::4, ::4], max(int(6 / (4 * s)), 3))
        low = np.repeat(np.repeat(low, 4, 0), 4, 1)[:ground.shape[0], :ground.shape[1]]
        self._rise = ground - low
        roofs = roofedges.roofs(ground, s) > 0
        self._beside = _spread(roofs, BESIDE / s)

    def look(self, cameras, photos: SmallPhotos, gains, falloff, view, hidden, progress,
             painter=None) -> None:
        """view(camera, rows, columns) and hidden(i, rows, columns) work on node slices."""
        height, width = self.rough.shape
        pad = int(np.ceil(_AROUND / self.spacing))
        tiles = [(r, c) for r in range(0, height, _TILE) for c in range(0, width, _TILE)
                 if self.trusted[r:r + _TILE, c:c + _TILE].any()]
        if painter:
            try:
                painter.small(photos.data)
            except RuntimeError as exc:
                print(f"Comparing the photos on the processor: {exc}", file=sys.stderr)
                painter = None

        def work(corner):
            r, c = corner
            rows = slice(max(r - pad, 0), min(r + _TILE + pad, height))
            columns = slice(max(c - pad, 0), min(c + _TILE + pad, width))
            core = (slice(r - rows.start, min(r + _TILE, height) - rows.start),
                    slice(c - columns.start, min(c + _TILE, width) - columns.start))
            return corner, self._tile(cameras, photos, gains, falloff, view, hidden, rows, columns,
                                      core, painter)

        pool = ThreadPoolExecutor(_WORKERS)
        try:
            for done, ((r, c), made) in enumerate(pool.map(work, tiles)):
                progress((done + 1) / len(tiles))
                if made is None:
                    continue
                ground, tree, green, against = made
                here = slice(r, r + _TILE), slice(c, c + _TILE)
                self.ground[here], self.tree[here], self.green[here] = ground, tree, green
                for i, values in against:
                    if values.any():
                        self._kept.setdefault(i, []).append(
                            (r, c, values.shape, zlib.compress(values.tobytes(), 1)))
        finally:
            pool.shutdown(cancel_futures=True)
        del self._soft, self._softer, self._bumpy, self._uneven, self._rise, self._beside

    def against(self, photo: int, window) -> np.ndarray:
        """How much less a photo counts at each node of a window."""
        rows, columns = window
        out = np.zeros((rows.stop - rows.start, columns.stop - columns.start), np.float32)
        for r, c, shape, packed in self._kept.get(photo, ()):
            top, bottom = max(r, rows.start), min(r + shape[0], rows.stop)
            left, right = max(c, columns.start), min(c + shape[1], columns.stop)
            if top < bottom and left < right:
                values = np.frombuffer(zlib.decompress(packed), np.uint8).reshape(shape)
                out[top - rows.start:bottom - rows.start, left - columns.start:right - columns.start] \
                    = values[top - r:bottom - r, left - c:right - c] / np.float32(_LEVELS)
        return out

    def _tile(self, cameras, photos, gains, falloff, view, hidden, rows, columns, core,
              painter=None):
        here = rows, columns
        found = []
        for i, camera in enumerate(cameras):
            seen_here = view(camera, rows, columns)
            if seen_here and seen_here[3].any():
                window, _, score, seen = seen_here
                found.append((float(np.where(seen, score, -3).sum() - 3 * (self.rough[here].size
                                                                          - seen.size)), i, seen_here))
        if not found:
            return None
        found.sort(key=lambda f: -f[0])
        extra, found = found[MOST:], found[:MOST]
        judged = None
        if painter:
            try:
                with painter.stack() as stack:
                    stack.load(found, photos, gains, falloff, hidden, rows, columns,
                               self.rough[here].shape)
                    judged = self._decide(stack, here)
            except RuntimeError as exc:  # the card gave up: the processor does this tile
                print(f"Comparing the photos on the processor: {exc}", file=sys.stderr)
        if judged is None:
            judged = self._judge(*self._sample(found, photos, gains, falloff, hidden, rows,
                                               columns), here)
        ground, tree, green, against = judged
        kept = [(i, a[core]) for (_, i, _), a in zip(found, against)]
        kept += [(i, np.full(tree[core].shape, 30, np.uint8)) for _, i, _ in extra]
        return ground[core], tree[core], green[core], kept

    def _sample(self, found, photos, gains, falloff, hidden, rows, columns):
        """(colour, burnt, sees, behind, close) of every photo at every node of a tile."""
        here = rows, columns
        shape = self.rough[here].shape
        count = len(found)
        colour = np.full((count, *shape, 3), np.nan, np.float32)
        burnt = np.zeros((count, *shape), np.float32)
        sees = np.zeros((count, *shape), bool)
        close = np.zeros((count, *shape), bool)  # to what is hidden, or hidden
        behind = np.zeros((count, *shape), bool)
        for k, (_, i, (window, uv, _, seen)) in enumerate(found):
            small, scale = photos[i]
            h, w = small.shape[:2]
            u, v = uv[0] * scale - 0.5, uv[1] * scale - 0.5
            ok = seen & (u > 0) & (v > 0) & (u < w - 1) & (v < h - 1)
            u, v = np.clip(u, 0, w - 1.001), np.clip(v, 0, h - 1.001)
            x, y = u.astype(np.int32), v.astype(np.int32)
            fx, fy = (u - x)[..., None], (v - y)[..., None]
            raw = ((small[y, x] * (1 - fx) + small[y, x + 1] * fx) * (1 - fy)
                   + (small[y + 1, x] * (1 - fx) + small[y + 1, x + 1] * fx) * fy)
            out = (((u - w / 2) ** 2 + (v - h / 2) ** 2) / (w * w / 4 + h * h / 4))[..., None]
            lit = raw * gains[i] * np.exp(-(falloff[0] + falloff[1] * out) * out)
            colour[k][window] = np.where(ok[..., None], lit, np.nan)
            burnt[k][window] = ok & (raw.max(-1) > 249)
            sees[k][window] = seen
            behind[k], close[k] = hidden(i, rows, columns)
        return colour, burnt, sees, behind, close

    def _judge(self, colour, burnt, sees, behind, close, here):
        return self._decide(_Stack(colour, burnt, sees, behind, close), here)

    def _decide(self, stack, here):
        s = self.spacing
        rough, rise, owner = self.rough[here], self._rise[here], self.owner[here]
        usual, views, few, agree, unburnt = stack.first(0.5 / s)
        # Trees: green and bumpy.
        broad = ndimage.gaussian_filter(usual, (0.25 / s, 0.25 / s, 0))
        green = _greenness(broad)
        bumpy = self._bumpy[here]
        tree = _spread((green > 0.06) & (bumpy > 0.10), 0.5 / s) & (green > 0.02) & (bumpy > 0.06)
        # Grass at the foot of a wall is green, and looks bumpy because of the drop beside it.
        tree &= (rise > TALL) | ~self._beside[here]
        r = max(int(0.4 / s), 1)
        disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
        tree = ndimage.binary_opening(np.pad(tree, r, mode="edge"), disk)[r:-r, r:-r]
        labels, _ = ndimage.label(tree)
        area = np.bincount(labels.ravel()) * s * s
        rim = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        wood = area > 60  # a palm or bush standing alone is drawn whole: see objects
        wood[rim] = area[rim] > 3
        wood[0] = False
        alone = tree & ~wood[labels]
        tree = wood[labels] & (owner == 0)
        soft = np.clip(ndimage.gaussian_filter(tree.astype(np.float32), 0.15 / s) * 2 - 1, 0, 1)
        views = ndimage.gaussian_filter(views, 0.5 / s)
        scarce = np.clip((8 - views) / 4, 0, 1)
        smooth = self._soft[here] * (1 - scarce) + self._softer[here] * scarce
        ground = rough * (1 - soft) + smooth * soft

        # Where the surface is level, photos of the same spot should agree.
        uneven = self._uneven[here]
        level = ((uneven < 0.03) | ((uneven < 0.08) & (rise < 0.5))) & ~tree
        leafy = _spread(alone | tree | ((green > 0.06) & (rise > 1)), 0.4 / s)
        near_tree = _spread(leafy | ((owner > 0) & (green > 0.03)), 1.5 / s)
        calm = level & agree & ~leafy

        leaves, odd = stack.second(max(int(0.5 / s), 1), near_tree, level)
        odd = [self._moved(o, leafy | leaf) for o, leaf in zip(odd, leaves)]
        cars = (owner > 0) & ((rise > 0.4) | (green > 0.03))
        against = stack.third(0.5 / s, 0.6 / s, odd, calm, level, tree, cars, rise)
        return ground.astype(np.float32), soft.astype(np.float32), green > 0.03, against

    def _moved(self, odd: np.ndarray, leaves: np.ndarray) -> np.ndarray:
        """Whole things, with some room around them, from the nodes that look wrong."""
        odd = ndimage.binary_opening(odd)
        if not odd.any():
            return odd
        room = 12
        odd = ndimage.binary_closing(np.pad(odd, room), iterations=6)
        odd = ndimage.binary_fill_holes(odd)[room:-room, room:-room]
        odd = ndimage.binary_opening(odd, iterations=3)
        labels, _ = ndimage.label(odd)
        area = np.bincount(labels.ravel()) * self.spacing ** 2
        area[np.unique(labels[leaves])] = 0
        area[0] = 0
        return _spread(area[labels] > 0.4, 0.6 / self.spacing)
