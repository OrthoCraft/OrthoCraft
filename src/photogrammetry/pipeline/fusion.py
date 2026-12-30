"""Joining the depth maps into one cloud on the graphics card (native/fuse.cu).

Photo by photo rather than block by block: each photo is compared with the ones around it,
and writes only the surface that no other photo sees better. So nothing is written twice, no
ground has to be done again where blocks meet, and memory doesn't grow with the site.
"""

from __future__ import annotations

import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .. import native

AROUND = 16  # the most photos each one is compared with
ENOUGH = 0.03  # of the photo's tie points a photo must share to be compared with it
AHEAD = 3  # depth maps read from the disk in advance
SPARE = 900 << 20  # bytes of the card left for the screen and other programs
ANGLED = 10.0  # degrees from straight down: a photo tilted more than this is an angled one
# Straight-down photos are the survey when they are at least this share of the set. An oblique
# flight that takes one straight down with every four angled has 20%.
STRAIGHT_SHARE = 0.15
# An angled photo's point is left out if straight-down photos have surface this close to it:
NEAR_FLAT = 0.25  # metres, the side of the squares of ground looked in (and the ones around)
NEAR_HIGH = 0.3  # metres above or below
FEW = 3  # straight-down points a small box needs before it counts as surface


@dataclass
class Rules:
    near: float = 0.0025  # difference in depth that still agrees, as a share of the depth
    turn: float = 0.7  # smallest cosine between the normals
    sharp: float = 0.0005  # how soon an estimate off the mean loses its say, likewise a share
    through: float = 0.01  # a photo seeing this much further sees through the point
    most_through: int = 1  # drop points seen through by more than this many times the agreeing


@dataclass
class DepthMap:
    depth: np.ndarray
    normal: np.ndarray
    conf: np.ndarray
    rgb: np.ndarray
    K: np.ndarray
    R: np.ndarray
    C: np.ndarray


def read(path: Path) -> DepthMap:
    """An OpenMVS .dmap with the straightened photo kept beside it."""
    data = np.fromfile(path, np.uint8)
    head = data[:1 << 16].tobytes()
    magic, kind, _, wide, high, width, height, _, _ = struct.unpack_from("<2sBB4I2f", head)
    if magic != b"DR" or not kind & 1 or not kind & 2:
        raise RuntimeError("An OpenMVS depth map is not in the expected form.")
    at = 28
    at += 2 + struct.unpack_from("<H", head, at)[0]
    at += 4 + 4 * struct.unpack_from("<I", head, at)[0]
    camera = np.frombuffer(head, "<f8", 21, at)
    at += 21 * 8
    n = width * height

    def part(count: int) -> np.ndarray:
        nonlocal at
        values = data[at:at + 4 * count]
        if len(values) < 4 * count:
            raise RuntimeError("A depth map file is cut short.")
        at += 4 * count
        return values.view("<f4") if at % 4 == 0 else np.frombuffer(values.tobytes(), "<f4")

    depth = part(n).reshape(height, width)
    normal = part(3 * n).reshape(height, width, 3)
    conf = part(n).reshape(height, width) if kind & 4 else np.ones((height, width), np.float32)
    K = camera[:9].copy()
    if (wide, high) != (width, height):  # K is for the photo; pixel centres are whole numbers
        a, b = width / wide, height / high
        K[0] *= a
        K[4] *= b
        K[2] = (K[2] + 0.5) * a - 0.5
        K[5] = (K[5] + 0.5) * b - 0.5
    picture = next(p for p in path.parent.glob(f"{path.stem}.*") if p.suffix != ".dmap")
    with Image.open(picture) as image:
        image = image.convert("RGB")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BOX)
        rgb = np.asarray(image)
    # Only the part with depths: on a Fine Detail patch that is a small share of the photo.
    rows, columns = _measured(depth)
    K[2] -= columns.start
    K[5] -= rows.start
    return DepthMap(*(a[rows, columns] for a in (depth, normal, conf, rgb)), K,
                    camera[9:18].copy(), camera[18:].copy())


def _measured(depth: np.ndarray) -> tuple[slice, slice]:
    """The rows and columns that hold any depth (at least one of each)."""
    have = depth > 0
    found = []
    for across in (1, 0):
        at = np.flatnonzero(have.any(across))
        found.append(slice(int(at[0]), int(at[-1]) + 1) if len(at) else slice(0, 1))
    return found[0], found[1]


def _pixels(path: Path) -> int:
    """How many pixels of a .dmap read() will keep."""
    with open(path, "rb") as f:
        head = f.read(1 << 16)
        width, height = struct.unpack_from("<2I", head, 12)
        at = 28
        at += 2 + struct.unpack_from("<H", head, at)[0]
        at += 4 + 4 * struct.unpack_from("<I", head, at)[0] + 21 * 8
        f.seek(at)
        depth = np.fromfile(f, "<f4", width * height).reshape(height, width)
    rows, columns = _measured(depth)
    return (rows.stop - rows.start) * (columns.stop - columns.start)


def neighbours(photos: np.ndarray, shared: np.ndarray, ties: np.ndarray) -> dict[int, list[int]]:
    """The photos each one is compared with, those sharing most tie points first.

    shared: (m, m) tie points two photos both see; ties: (m,) how many each has."""
    found = {}
    there = np.zeros(len(shared), bool)
    there[photos] = True
    for i in map(int, photos):
        row = np.where(there, shared[i], 0)
        best = np.argsort(-row, kind="stable")[:AROUND]
        found[i] = [int(k) for k in best if row[k] > ENOUGH * ties[i] and k != i]
    return found


def order(photos: np.ndarray, centres: np.ndarray) -> list[int]:
    """The photos in strips back and forth, so that ones after each other share neighbours."""
    spot = centres[photos] - centres[photos].min(0)
    size = np.maximum(spot.max(0), 1e-6)
    along = int(size[1] < size[0])  # strips run across the short side of the site
    strips = max(int(round(np.sqrt(len(photos) * size[along ^ 1] / size[along] / 2))), 1)
    strip = np.minimum((spot[:, along ^ 1] / size[along ^ 1] * strips).astype(int), strips - 1)
    place = np.where(strip % 2, -spot[:, along], spot[:, along])
    return [int(photos[k]) for k in np.lexsort((place, strip))]


def tilt(path: Path) -> float:
    """Degrees between a depth map's line of sight and straight down."""
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    at = 28
    at += 2 + struct.unpack_from("<H", head, at)[0]
    at += 4 + 4 * struct.unpack_from("<I", head, at)[0]
    R = np.frombuffer(head, "<f8", 21, at)[9:18]
    return float(np.degrees(np.arccos(np.clip(-R[8], -1.0, 1.0))))


class Covered:
    """Where the straight-down photos already have surface.

    Angled photos see the ground at a slant and measure it a little high, which shows as a
    second, fainter layer. So their points are only for what the others missed: walls,
    under eaves."""

    def __init__(self):
        self.parts: list[np.ndarray] = []
        self.keys: np.ndarray | None = None

    @staticmethod
    def _cells(xyz: np.ndarray) -> np.ndarray:
        size = np.array([NEAR_FLAT, NEAR_FLAT, NEAR_HIGH / 2])
        return np.floor(xyz / size).astype(np.int64) + (1 << 19)

    @staticmethod
    def _key(cells: np.ndarray) -> np.ndarray:
        return (cells[:, 0] << 40) | (cells[:, 1] << 20) | cells[:, 2]

    def add(self, xyz: np.ndarray) -> None:
        self.parts.append(np.stack(np.unique(self._key(self._cells(xyz)), return_counts=True)))
        self.keys = None

    def has(self, xyz: np.ndarray) -> np.ndarray:
        """Which of these points have straight-down surface close by."""
        if self.keys is None:
            keys, count = (np.concatenate([p[i] for p in self.parts] or [np.empty(0, np.int64)])
                           for i in (0, 1))
            keys, back = np.unique(keys, return_inverse=True)
            self.keys = keys[np.bincount(back, count, len(keys)) >= FEW]
        found = np.zeros(len(xyz), bool)
        if not len(self.keys):
            return found
        keys = self._key(self._cells(xyz))
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                for z in (-2, -1, 0, 1, 2):
                    other = keys + (x << 40) + (y << 20) + z
                    at = np.minimum(np.searchsorted(self.keys, other), len(self.keys) - 1)
                    found |= self.keys[at] == other
        return found


def join(maps: Path, photos: np.ndarray, centres: np.ndarray, shared: np.ndarray,
         ties: np.ndarray, sink, point: np.dtype, least: int, progress,
         rules: Rules = Rules(), only=None) -> int:
    """Append the joined points to sink as `point` records (metres from the origin).

    maps: folder of <photo>.dmap and its picture; least: photos that must agree; only: photos
    to write points for, or None for all; progress(share). Returns how many were written."""
    photos = np.array([k for k in photos if (maps / f"{int(k)}.dmap").exists()], int)
    around = neighbours(photos, shared, ties)
    angled = {int(k) for k in photos if tilt(maps / f"{int(k)}.dmap") > ANGLED}
    if len(photos) - len(angled) < STRAIGHT_SHARE * len(photos):
        angled = set()  # too few look straight down to cover the site, so all are the survey
    todo = [k for k in order(photos, centres) if only is None or k in only]
    todo.sort(key=lambda k: k in angled)  # straight-down first: angled ones fill in
    covered = Covered() if angled else None
    if not todo:
        return 0
    with ThreadPoolExecutor(AHEAD) as pool:
        pixels = max(pool.map(lambda k: _pixels(maps / f"{int(k)}.dmap"), photos))
    written = 0
    with native.Fuser(pixels, AROUND * 3, SPARE) as card, ThreadPoolExecutor(AHEAD) as pool:
        # Every map a photo needs must be on the card at once.
        around = {i: some[:card.slots - 1] for i, some in around.items()}
        wanted = [k for i in todo for k in (i, *around[i])]  # in the order they are asked for
        held: OrderedDict[int, int] = OrderedDict()  # photo: its slot, least recently used first
        coming: dict = {}
        at = 0

        def need(k: int) -> int:
            """The slot of a photo's map, loading it if it isn't on the card."""
            nonlocal at
            if k in held:
                held.move_to_end(k)
                at += 1
                return held[k]
            for later in wanted[at:at + 4 * AROUND]:
                if len(coming) >= AHEAD:
                    break
                if later not in held and later not in coming:
                    coming[later] = pool.submit(read, maps / f"{later}.dmap")
            made = coming.pop(k, None)
            made = made.result() if made else read(maps / f"{k}.dmap")
            slot = len(held) if len(held) < card.slots else held.popitem(last=False)[1]
            card.load(slot, made)
            held[k] = slot
            at += 1
            return slot

        for done, i in enumerate(todo):
            progress(done / len(todo))
            card.start(need(i), rules, least)
            for turn in (False, True):
                if turn:
                    card.turn()
                    at -= len(around[i])
                for k in around[i]:
                    card.look(need(k))
            made = card.take()
            points = np.zeros(len(made), point)
            for name in point.names:
                points[name] = made[name]
            if covered is not None:
                if i in angled:
                    points = points[~covered.has(points["xyz"])]
                else:
                    covered.add(points["xyz"])
            sink.write(points.tobytes())
            written += len(points)
    return written
