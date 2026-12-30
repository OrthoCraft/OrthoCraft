"""GPU code, built with build.cmd. Everything here has a processor fallback."""

from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
from contextlib import contextmanager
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


def _load_ortho():
    path = _DLL.with_name("ortho.dll")
    if not path.exists():
        return None
    try:
        dll = ctypes.CDLL(str(path))
        if not dll.ortho_ready():
            return None
    except (OSError, AttributeError) as exc:
        print(f"GPU drawing is unavailable: {exc}", file=sys.stderr)
        return None

    def array(kind):
        return np.ctypeslib.ndpointer(kind, flags="C_CONTIGUOUS")

    number, real, double = ctypes.c_int, ctypes.c_float, ctypes.c_double
    bytes_, floats, doubles = array(np.uint8), array(np.float32), array(np.float64)
    dll.ortho_error.restype = ctypes.c_char_p
    dll.ortho_view.argtypes = [doubles, doubles, floats, number, number, doubles, doubles, doubles,
                               double, double, floats, floats, floats, bytes_]
    dll.ortho_blocked.argtypes = [floats] + [number] * 6 + [doubles] * 3 + [double] * 3 + [real, bytes_]
    dll.ortho_photo.argtypes = [bytes_, number, number]
    dll.ortho_blend.argtypes = [bytes_] + [floats] * 5 + [number] * 3 + [floats, floats, real]
    dll.ortho_edges_open.argtypes = [number] + [doubles] * 3 + [floats] * 4 + [doubles] + [
        number] * 2 + [double] * 3
    dll.ortho_edges_add.argtypes = [array(np.int32), number] + [doubles] * 3 + [floats] * 2 + [
        double] * 4 + [real] * 3
    dll.ortho_edges_read.argtypes = [floats, floats]
    dll.ortho_small.argtypes = [bytes_, ctypes.c_longlong]
    dll.ortho_stack_open.argtypes = [number] * 4
    dll.ortho_stack_layer.argtypes = [number, number, ctypes.c_longlong, number, number, real,
                                      floats, floats, floats, floats, bytes_]
    dll.ortho_stack_first.argtypes = [number, bytes_, bytes_, double, number, floats, floats,
                                      bytes_, bytes_, bytes_]
    dll.ortho_stack_second.argtypes = [number, number] + [bytes_] * 4
    dll.ortho_stack_third.argtypes = [number, double, double, bytes_, bytes_, floats, double,
                                      number, number, bytes_]
    return dll


class Painter:
    """The card's side of pipeline/ortho.py. One call at a time reaches the card."""

    def __init__(self, dll):
        self._dll = dll
        self.lock = threading.RLock()
        self._free = queue.LifoQueue()  # room on the card for tiles worked on side by side
        for slot in range(4):
            self._free.put(slot)

    def small(self, photos: np.ndarray) -> None:
        """Every photo's small copy, one after another, for the stacks to read."""
        photos = np.ascontiguousarray(photos, np.uint8)
        self._call("ortho_small", photos, photos.size)

    @contextmanager
    def stack(self):
        slot = self._free.get()
        try:
            yield Stack(self, slot)
        finally:
            self._free.put(slot)

    def _call(self, name: str, *args) -> None:
        with self.lock:
            if getattr(self._dll, name)(*args):
                raise RuntimeError(self._dll.ortho_error().decode(errors="replace"))

    def view(self, east, north, ground, C, R, lens, edge: float, above: float):
        """(u, v, score, seen) of a window of the surface grid."""
        east, north = (np.ascontiguousarray(a, np.float64) for a in (east, north))
        ground = np.ascontiguousarray(ground, np.float32)
        u, v, score = (np.empty(ground.shape, np.float32) for _ in range(3))
        seen = np.empty(ground.shape, np.uint8)
        self._call("ortho_view", east, north, ground, len(east), len(north), _nine(C), _nine(R),
                   _nine(lens), edge, above, u, v, score, seen)
        return u, v, score, seen.view(bool)

    def blocked(self, ground, window, east, north, C, spacing, sight, clearance) -> np.ndarray:
        rows, columns = window
        ground = np.ascontiguousarray(ground, np.float32)
        out = np.empty((rows.stop - rows.start, columns.stop - columns.start), np.uint8)
        self._call("ortho_blocked", ground, ground.shape[1], ground.shape[0], rows.start,
                   columns.start, out.shape[1], out.shape[0],
                   np.ascontiguousarray(east, np.float64), np.ascontiguousarray(north, np.float64),
                   _nine(C), spacing, sight, clearance, float(ground.max()), out)
        return out.view(bool)

    def photo(self, image: np.ndarray) -> None:
        self._call("ortho_photo", np.ascontiguousarray(image), image.shape[1], image.shape[0])

    def blend(self, patch, weight, total, u, v, lit, step, gain, falloff, knee) -> None:
        """Blend the photo into patch, a contiguous block of the map's pixels."""
        nodes = [np.ascontiguousarray(a, np.float32) for a in (weight, total, u, v, lit)]
        self._call("ortho_blend", patch, *nodes, *weight.shape, step,
                   np.ascontiguousarray(gain, np.float32), np.asarray(falloff, np.float32), knee)

    def edges_open(self, east, north, z, top, out_e, out_n, light, grid, low, cell) -> None:
        doubles = [np.ascontiguousarray(a, np.float64) for a in (east, north, z)]
        floats = [np.ascontiguousarray(a, np.float32) for a in (top, out_e, out_n, light)]
        grid = np.ascontiguousarray(grid, np.float64)
        self._call("ortho_edges_open", len(doubles[0]), *doubles, *floats, grid, grid.shape[1],
                   grid.shape[0], float(low[0]), float(low[1]), float(cell))
        self._call("ortho_edges_start")

    def edges_add(self, part, C, R, lens, gain, falloff, edge, sight, past, drop, feather, unseen,
                  knee) -> None:
        self._call("ortho_edges_add", np.ascontiguousarray(part, np.int32), len(part), _nine(C),
                   _nine(R), _nine(lens), np.ascontiguousarray(gain, np.float32),
                   np.asarray(falloff, np.float32), edge, sight, past, drop, feather, unseen, knee)

    def edges_read(self, count: int):
        colour, total = np.empty((count, 3), np.float32), np.empty(count, np.float32)
        self._call("ortho_edges_read", colour, total)
        return colour, total

    def release(self) -> None:
        with self.lock:
            self._dll.ortho_release()

    def edges_close(self) -> None:
        with self.lock:
            self._dll.ortho_edges_close()


class Stack:
    """The card's side of pipeline/choose.py's _Stack: the photos of one tile."""

    def __init__(self, painter: Painter, slot: int):
        self._painter, self._slot = painter, slot

    def load(self, found, photos, gains, falloff, hidden, rows, columns, shape) -> None:
        from ..pipeline.choose import MOST, NEAR_ROOF, PALE, _LEVELS

        self._rules = PALE, NEAR_ROOF, _LEVELS
        layers = len(found)
        assert layers <= MOST
        self.shape, self.layers = shape, layers
        self._painter._call("ortho_stack_open", self._slot, layers, *shape)
        self._behind, self._close = (np.zeros((layers, *shape), np.uint8) for _ in range(2))
        u, v = np.empty(shape, np.float32), np.empty(shape, np.float32)
        seen = np.empty(shape, np.uint8)
        falloff = np.asarray(falloff, np.float32)
        for k, (_, i, (window, uv, _, sees)) in enumerate(found):
            start, size, scale = photos.at[i]
            u.fill(0)
            v.fill(0)
            seen.fill(0)
            u[window], v[window], seen[window] = uv[0], uv[1], sees
            self._painter._call("ortho_stack_layer", self._slot, k, start, size[1], size[0], scale,
                                np.ascontiguousarray(gains[i], np.float32), falloff, u, v, seen)
            self._behind[k], self._close[k] = hidden(i, rows, columns)

    def first(self, sigma: float):
        usual = np.empty((*self.shape, 3), np.float32)
        views = np.empty(self.shape, np.float32)
        few, agree, unburnt = (np.empty(self.shape, np.uint8) for _ in range(3))
        self._painter._call("ortho_stack_first", self._slot, self._behind, self._close, sigma,
                            self._rules[0], usual, views, few, agree, unburnt)
        return usual, views, few.view(bool), agree.view(bool), unburnt.view(bool)

    def second(self, size: int, near_tree, level):
        leaf, odd = (np.empty((self.layers, *self.shape), np.uint8) for _ in range(2))
        self._painter._call("ortho_stack_second", self._slot, size,
                            np.ascontiguousarray(near_tree, np.uint8),
                            np.ascontiguousarray(level, np.uint8), leaf, odd)
        return leaf.view(bool), odd.view(bool)

    def third(self, sigma: float, wide: float, odd, calm, level, tree, cars, rise):
        against = np.empty((self.layers, *self.shape), np.uint8)
        masks = np.ascontiguousarray(np.stack([calm, level, tree, cars]), np.uint8)
        self._painter._call("ortho_stack_third", self._slot, sigma, wide,
                            np.ascontiguousarray(np.stack(odd), np.uint8), masks,
                            np.ascontiguousarray(rise, np.float32), self._rules[1], self._rules[2],
                            int(tree.any()), against)
        return against


def _nine(values) -> np.ndarray:
    """A camera's numbers as the card wants them: doubles, a missing k3 as 0."""
    values = np.ravel(np.asarray(values, np.float64))
    return np.ascontiguousarray(np.pad(values, (0, max(9 - len(values), 0))))


def painter() -> Painter | None:
    """None when there is no usable graphics card or the code isn't built."""
    if os.environ.get("PHOTOGRAMMETRY_ORTHO_CPU"):
        return None
    dll = _load_ortho()
    return Painter(dll) if dll else None
