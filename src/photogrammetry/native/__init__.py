"""GPU code, built with build.cmd. Everything here has a processor fallback."""

from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path

import numpy as np

_DLL = Path(__file__).with_name("bin") / "sharpen.dll"


def _load():
    if not _DLL.exists():
        return None
    try:
        dll = ctypes.CDLL(str(_DLL))
        if not dll.gpu_ready():
            return None
    except (OSError, AttributeError) as exc:
        print(f"GPU sharpening is unavailable: {exc}", file=sys.stderr)
        return None

    def array(kind, **flags):
        return np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS", **flags)

    number = ctypes.c_int
    dll.gpu_align.argtypes = [array(np.uint8), number, number, number, number, array(np.float32),
                              array(np.float64), array(np.float64), array(np.float64), number,
                              ctypes.c_double, ctypes.c_double, array(np.float64),
                              array(np.float32)]
    dll.gpu_error.restype = ctypes.c_char_p
    return dll


class Aligner:
    """refine._align on the graphics card."""

    def __init__(self, dll):
        self._dll = dll
        self._one_at_a_time = threading.Lock()

    def __call__(self, image, patterns, start, shape, offsets, iterations, furthest, still):
        n, m = len(start), len(offsets)
        shift, alike = np.empty((n, 2)), np.empty(n, np.float32)
        arrays = [np.ascontiguousarray(a, t) for a, t in (
            (patterns, np.float32), (start, np.float64), (shape, np.float64),
            (offsets, np.float64))]
        with self._one_at_a_time:
            if self._dll.gpu_align(np.ascontiguousarray(image), image.shape[1], image.shape[0],
                                   n, m, *arrays, iterations, furthest, still, shift, alike):
                raise RuntimeError(self._dll.gpu_error().decode(errors="replace"))
        return shift, alike


def aligner() -> Aligner | None:
    """None when there is no usable graphics card or the code isn't built."""
    dll = _load()
    return Aligner(dll) if dll else None


def _load_fuse():
    path = _DLL.with_name("fuse.dll")
    if not path.exists():
        return None
    try:
        dll = ctypes.CDLL(str(path))
        if not dll.fuse_ready():
            return None
    except (OSError, AttributeError) as exc:
        print(f"GPU joining is unavailable: {exc}", file=sys.stderr)
        return None

    def array(kind):
        return np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS")

    number, real = ctypes.c_int, ctypes.c_float
    dll.fuse_error.restype = ctypes.c_char_p
    dll.fuse_open.argtypes = [ctypes.c_longlong, number, ctypes.c_longlong]
    dll.fuse_load.argtypes = [number] * 3 + [array(np.float32)] * 3 + [array(np.uint8)] + [
        array(np.float64)] * 3
    dll.fuse_start.argtypes = [number, real, real, real, real, number, number]
    dll.fuse_look.argtypes = [number]
    dll.fuse_take.argtypes = [array(_FUSED), number]
    return dll


# As struct Point in fuse.cu.
_FUSED = np.dtype({"names": ["xyz", "normal", "rgb"],
                   "formats": [("<f4", 3), ("<f4", 3), ("u1", 3)],
                   "offsets": [0, 12, 24], "itemsize": 28})


def can_fuse() -> bool:
    """Whether there is a usable graphics card and the code is built."""
    return _load_fuse() is not None


class Fuser:
    """The card's side of pipeline/fusion.py: slots that hold depth maps, and the joining."""

    def __init__(self, pixels: int, most: int, spare: int):
        self._dll = _load_fuse()
        if self._dll is None:
            raise RuntimeError("The GPU joining step isn't available.")
        self.slots = self._dll.fuse_open(pixels, most, spare)
        if not self.slots:
            raise MemoryError("The graphics card is out of memory: try a smaller Image Scale.")
        self._room = np.empty(pixels, _FUSED)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._dll.fuse_close()

    def _check(self, failed: int) -> None:
        if failed:
            raise RuntimeError(self._dll.fuse_error().decode(errors="replace"))

    def load(self, slot: int, m) -> None:
        height, width = m.depth.shape
        arrays = [np.ascontiguousarray(a, np.float32) for a in (m.depth, m.normal, m.conf)]
        self._check(self._dll.fuse_load(slot, width, height, *arrays,
                                        np.ascontiguousarray(m.rgb), m.K, m.R, m.C))

    def start(self, slot: int, rules, least: int) -> None:
        self._check(self._dll.fuse_start(slot, rules.near, rules.turn, rules.sharp, rules.through,
                                         least, rules.most_through))

    def look(self, slot: int) -> None:
        self._check(self._dll.fuse_look(slot))

    def turn(self) -> None:
        self._check(self._dll.fuse_turn())

    def take(self) -> np.ndarray:
        count = self._dll.fuse_take(self._room, len(self._room))
        self._check(count < 0)
        return self._room[:count]
