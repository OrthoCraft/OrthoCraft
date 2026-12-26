"""Depth maps measured once and shared between blocks.

Blocks of ground overlap in the photos they use, so measuring depth block by block does many
photos twice or more. Here each photo is measured once, in a group of its neighbours, and
every block that needs it gets a copy of its OpenMVS .dmap file. A .dmap names the views it
was checked against by their number in the scene, so the numbers are rewritten for each.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

GROUP = 100  # the most photos of its own a depth group measures
HELPERS = 8  # neighbours from outside the group that each of its photos brings along
_NAME = 2 + 2 + 4 * 4 + 4 * 2  # magic, type, image and depth sizes, depth range


def views(data: bytes) -> tuple[int, list[int]]:
    """(where the list starts, the view numbers: the photo itself first) of a .dmap."""
    if data[:2] != b"DR":
        raise RuntimeError("An OpenMVS depth map is not in the expected form.")
    at = _NAME + 2 + struct.unpack_from("<H", data, _NAME)[0]
    count = struct.unpack_from("<I", data, at)[0]
    return at, list(struct.unpack_from(f"<{count}I", data, at + 4))


def picture(path: Path) -> str:
    """The photo a .dmap was measured on, as its scene names it."""
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    length = struct.unpack_from("<H", head, _NAME)[0]
    return head[_NAME + 2:_NAME + 2 + length].decode()


def copy(source: Path, target: Path, number: dict[int, int]) -> None:
    """Copy a .dmap with its view numbers changed. Views not in number are left out."""
    with open(source, "rb") as f, open(target, "wb") as g:
        head = f.read(1 << 16)
        at, old = views(head)
        if old[0] not in number:
            raise RuntimeError("A depth map is for a photo this block doesn't have.")
        new = [number[v] for v in old if v in number]
        g.write(head[:at] + struct.pack(f"<I{len(new)}I", len(new), *new))
        g.write(head[at + 4 + 4 * len(old):])
        while chunk := f.read(1 << 24):
            g.write(chunk)


def groups(photos: np.ndarray, centres: np.ndarray, shared: np.ndarray,
           most: int = GROUP) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split photos into (its own, the whole scene) groups by where they were taken.

    centres: (m, 2) camera positions; shared: (m, m) tie points two photos both see."""
    todo, done = [np.asarray(photos)], []
    while todo:
        mine = todo.pop()
        if len(mine) > most:
            spot = centres[mine]
            axis = int(np.ptp(spot[:, 1]) > np.ptp(spot[:, 0]))
            order = mine[np.argsort(spot[:, axis], kind="stable")]
            todo += [order[len(order) // 2:], order[:len(order) // 2]]
            continue
        helpers = set()
        for photo in mine:
            best = np.argsort(shared[photo])[::-1][:HELPERS]
            helpers.update(int(i) for i in best if shared[photo, i] > 0)
        done.append((np.sort(mine), np.array(sorted(helpers.union(map(int, mine))))))
    return done
