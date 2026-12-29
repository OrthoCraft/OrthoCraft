"""Smart thinning: fewer points where the surface is flat, every point where it bends.

The cloud is judged in small cubes. A cube whose points lie on one plane (road, slab, roof)
needs few of them. Vegetation is rough everywhere and gets a moderate cut. Everything else,
and every cube beside it, keeps all its points: kerbs, eaves, corners, poles.

Points are only dropped, never moved. Where several compete for one place, the one closest
to the local plane stays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CUBE = 0.25  # metres: the size of the cube a plane is fitted to
FLAT = 0.015  # metres: how far from its plane (rms) a flat cube's points may lie
FLAT_SPACING = 0.04  # metres between the points kept on flat surfaces
CHUNK = 2_000_000
GROUND = 0.1  # metres: the square checked for lost ground
STEP = 0.03  # metres: a square's top falling or bottom rising this far is counted
NEAR = 0.15  # metres around a surveyed point
FULL = 0.3048  # metres around a surveyed point in which every measured point is kept
_HALF = 1 << 19  # cube numbers are kept positive; 20 bits each way


def _key(cells: np.ndarray) -> np.ndarray:
    c = cells + _HALF
    return (c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2]


def _sum_by(keys: np.ndarray, values: np.ndarray):
    """Rows of values added up per key."""
    keys, back = np.unique(keys, return_inverse=True)
    total = np.column_stack([np.bincount(back, values[:, i], len(keys))
                             for i in range(values.shape[1])])
    return keys, total


class Cubes:
    """What each cube of the cloud looks like. Add every point, then classify."""

    def __init__(self):
        self.parts: list[tuple] = []
        self.rows = 0

    def add(self, xyz: np.ndarray, rgb: np.ndarray) -> None:
        cells = np.floor(xyz / CUBE).astype(np.int64)
        x, y, z = (xyz - (cells + 0.5) * CUBE).T  # from the cube's middle, to stay precise
        rgb = rgb.astype(np.float64)
        green = (2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2] > 0.08 * np.maximum(rgb.sum(1), 1))
        values = np.column_stack([np.ones(len(x)), x, y, z, x * x, y * y, z * z,
                                  x * y, x * z, y * z, green])
        self.parts.append(_sum_by(_key(cells), values))
        self.rows += len(self.parts[-1][0])
        if self.rows > 8_000_000:
            self._merge()

    def _merge(self) -> None:
        keys, total = _sum_by(np.concatenate([k for k, _ in self.parts]),
                              np.concatenate([v for _, v in self.parts]))
        self.parts, self.rows = [(keys, total)], len(keys)

    def classify(self) -> None:
        self._merge()
        self.keys, s = self.parts[0]
        self.parts = []
        n = s[:, 0]
        mean = s[:, 1:4] / n[:, None]
        cov = np.empty((len(n), 3, 3))
        for column, (i, j) in zip(range(4, 10),
                                  ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            cov[:, i, j] = cov[:, j, i] = s[:, column] / n - mean[:, i] * mean[:, j]
        spread, axes = np.linalg.eigh(cov)
        self.mean, self.normal = mean, axes[:, :, 0]  # the plane: its middle and its normal
        rough = (n >= 6) & (np.sqrt(np.maximum(spread[:, 0], 0)) > FLAT)
        green = s[:, 10] > 0.5 * n
        # A flat cube beside a bend keeps everything too, so edges stay crisp.
        near_bend = np.zeros(len(n), bool)
        bends = self.keys[rough & ~green]
        for dx, dy, dz in ((x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)):
            other = bends + (dx * (1 << 40) + dy * (1 << 20) + dz)
            at = np.minimum(np.searchsorted(self.keys, other), len(self.keys) - 1)
            near_bend[at[self.keys[at] == other]] = True
        # 0: keep all, 1: vegetation, 2: flat
        self.kind = np.where(rough & green, 1, np.where(~rough & ~near_bend, 2, 0)).astype(np.int8)

    def choose(self, xyz: np.ndarray, spacing: float):
        """(the place each point competes for, or -1 to keep it; its distance from the plane)."""
        cells = np.floor(xyz / CUBE).astype(np.int64)
        at = np.searchsorted(self.keys, _key(cells))
        kind = self.kind[at]
        local = xyz - (cells + 0.5) * CUBE - self.mean[at]
        away = np.abs(np.einsum("ij,ij->i", local, self.normal[at])).astype(np.float32)
        flat = max(spacing, FLAT_SPACING)
        size = np.choose(kind, (1.0, max(2 * spacing, 0.025), flat))
        place = _key(np.floor(xyz / size[:, None]).astype(np.int64)) | (kind.astype(np.int64) << 60)
        place[kind == 0] = -1  # everything is kept there
        return place, away


def _closest(place: np.ndarray, away: np.ndarray, row: np.ndarray):
    """One entry per place: the one closest to its plane."""
    order = np.lexsort((away, place))
    place, away, row = place[order], away[order], row[order]
    first = np.ones(len(place), bool)
    first[1:] = place[1:] != place[:-1]
    return place[first], away[first], row[first]


def record_path(cloud: str | Path) -> Path:
    """Where the account of a cloud's thinning is kept."""
    return Path(cloud).with_name("dense_thinning.json")


class _Ground:
    """The lowest and highest point over each small square of ground."""

    def __init__(self):
        self.parts: list[tuple] = []

    def add(self, xyz: np.ndarray) -> None:
        cells = np.floor(xyz[:, :2] / GROUND).astype(np.int64)
        keys = (cells[:, 0] << 24) | cells[:, 1]
        self.parts.append(self._reduce(keys, xyz[:, 2], xyz[:, 2]))

    @staticmethod
    def _reduce(keys, low, high):
        order = np.argsort(keys)
        keys = keys[order]
        first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        return (keys[first], np.minimum.reduceat(low[order], first),
                np.maximum.reduceat(high[order], first))

    def result(self):
        return self._reduce(*(np.concatenate(column) for column in zip(*self.parts)))


def thin_las(cloud: str | Path, metres: float, spacing: float,
             progress=lambda f, message: None, marks=(), record: dict | None = None,
             keep_all=None, origin=None) -> tuple[int, int]:
    """Thin a LAS file in place. metres: size of the file's unit; spacing: between points,
    in metres, where all are kept. marks: (name, e, n) of surveyed points; nothing is
    thinned within FULL of one. Returns (points before, points after)."""
    import laspy

    cloud = Path(cloud)

    def chunks():
        with laspy.open(cloud) as reader:
            base = np.floor(reader.header.mins)
            for c in reader.chunk_iterator(CHUNK):
                xyz = np.column_stack([np.asarray(c.x), np.asarray(c.y), np.asarray(c.z)])
                yield c, (xyz - base) * metres

    with laspy.open(cloud) as reader:
        header, total = reader.header, reader.header.point_count
    if not total:
        return 0, 0
    cubes = Cubes()
    done = 0
    for c, xyz in chunks():
        cubes.add(xyz, np.column_stack([c.red, c.green, c.blue]))
        done += len(xyz)
        progress(0.4 * done / total, "Finding flat surfaces")
    cubes.classify()

    keep = np.zeros(total, bool)
    found: list[tuple] = []
    done = 0
    for c, xyz in chunks():
        place, away = cubes.choose(xyz, spacing)
        if marks:  # a 2 ft circle on each surveyed point stays as measured
            x, y = np.asarray(c.x), np.asarray(c.y)
            for _, e, n in marks:
                place[np.hypot(x - e, y - n) <= FULL / metres] = -1
        if keep_all is not None:  # an Area in metres from origin: nothing is thinned inside it
            with laspy.open(cloud) as reader:
                base = np.floor(reader.header.mins)
            place[keep_all.contains(xyz[:, :2] + (base[:2] - origin[:2]) * metres)] = -1
        row = np.arange(done, done + len(xyz))
        keep[row[place < 0]] = True
        compete = place >= 0
        found.append(_closest(place[compete], away[compete], row[compete]))
        done += len(xyz)
        progress(0.4 + 0.35 * done / total, "Thinning")
    _, _, rows = _closest(*(np.concatenate(column) for column in zip(*found)))
    keep[rows] = True
    del found, rows

    part = cloud.with_name(cloud.stem + ".part.las")  # never leave a half-written cloud
    done = 0
    before, after = _Ground(), _Ground()
    dropped = np.zeros(3, np.int64)
    near: list[tuple[list, list]] = [([], []) for _ in marks]
    with laspy.open(part, mode="w", header=header) as writer:
        for c, xyz in chunks():
            mine = keep[done:done + len(xyz)]
            writer.write_points(c[mine])
            if record is not None:
                before.add(xyz)
                after.add(xyz[mine])
                kind = cubes.kind[np.searchsorted(cubes.keys, _key(np.floor(xyz / CUBE).astype(np.int64)))]
                dropped += np.bincount(kind[~mine], minlength=3)[:3]
                x, y = np.asarray(c.x), np.asarray(c.y)
                for (name, e, n), found in zip(marks, near):
                    close = np.hypot(x - e, y - n) <= NEAR / metres
                    z = np.asarray(c.z)
                    found[0].append(z[close])
                    found[1].append(z[close & mine])
            done += len(xyz)
            progress(0.75 + 0.25 * done / total, "Saving the thinned cloud")
    part.replace(cloud)
    if record is not None:
        keys, low, high = before.result()
        kept_keys, kept_low, kept_high = after.result()
        at = np.searchsorted(keys, kept_keys)
        moved = (high[at] - kept_high > STEP) | (kept_low - low[at] > STEP)
        rows = []
        for (name, _, _), found in zip(marks, near):
            old, new = (np.concatenate(z) for z in found)
            rows.append([name, len(old), len(new),
                         float(np.median(old)) if len(old) else None,
                         float(np.median(new)) if len(new) else None])
        record.update(
            before=total, after=int(keep.sum()), flat_dropped=int(dropped[2]),
            vegetation_dropped=int(dropped[1]), ground_squares=len(keys),
            lost_squares=len(keys) - len(kept_keys), changed_squares=int(moved.sum()),
            widest_spacing=max(spacing, FLAT_SPACING), marks=rows)
    return total, int(keep.sum())
