"""Roughly where a ground point falls on each photo, before any processing.

Uses the camera's GPS position, gimbal angles and focal length. It is only good
enough to open a photo in the right place: there is no lens model, and the
aircraft's heights are not on the same datum as the control. Every mark made
improves the estimate.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from . import adjust as ba
from . import crs as crs_mod
from . import photos as photos_mod
from .project import ROLE_OFF, UNITS, GroundPoint, Photo, Project

_DIAGONAL_35MM = math.hypot(36, 24)


class Predictor:
    def __init__(self, project: Project):
        self.cs = cs = project.crs
        # Corrections to the camera positions, in project units. Photos facing
        # different ways get their own, as part of the error turns with the aircraft.
        self._offsets: dict[int, np.ndarray] = {}
        self._offset_unmarked = np.zeros(3)
        self._group: dict[str, int] = {}
        self._cameras: dict[str, tuple] = {}
        self._aligned = _aligned(project)
        if cs.is_local:
            return
        unit = UNITS[cs.unit]
        usable = [p for p in project.photos
                  if p.geolocated and p.alt is not None and p.yaw is not None
                  and p.pitch is not None and p.width]
        if not usable:
            return
        for p in usable:
            if p.focal_35 is None:  # added by an older version of the project
                _read_missing(p)
        # Aircraft heights are usually ellipsoidal and control orthometric. The
        # height above take-off tells roughly how far apart the two are.
        takeoff = [p.alt - p.rel_alt for p in usable if p.rel_alt is not None]
        heights = [p.z * unit for p in project.points]
        datum = float(np.median(takeoff) - np.median(heights)) if takeoff and heights else 0.0
        turn = _grid_turn(cs, usable[0])
        for p in usable:
            if not p.focal_35:
                continue
            e, n, _ = crs_mod.photo_position(p, cs)
            focal = p.focal_35 / _DIAGONAL_35MM * math.hypot(p.width, p.height)
            self._cameras[p.path] = (np.array([e, n, (p.alt - datum) / unit]),
                                     *_axes(p.yaw + turn, p.pitch, p.roll or 0.0),
                                     focal, p.width, p.height)
        self._group_by_heading()
        self._fit(project)

    def offset(self, path: str) -> np.ndarray:
        return self._offsets.get(self._group.get(path), self._offset_unmarked)

    def pixel(self, photo: Photo, point: GroundPoint) -> tuple[float, float] | None:
        """Where the point should be, possibly outside the picture."""
        exact = self._aligned.get(photo.path)
        if exact is not None:
            return _exact(exact, (point.e, point.n, point.z))
        camera = self._cameras.get(photo.path)
        return None if camera is None else _look(camera, (point.e, point.n, point.z), self.offset(photo.path))

    def disagreement(self, project: Project) -> dict[tuple[str, str], float]:
        """How far each mark is from where the others say it should be.

        In project units on the ground; a large value is probably a wrong click.
        Keys are (point name, photo path). Marks with nothing to compare against
        are left out. Once photos are aligned the real errors are known, so this
        rough check stops.
        """
        if self._aligned:
            return {}
        marks = self._marks(project)
        groups = [self._group[path] for _, path, _, _ in marks]
        out = {}
        for name, path, xyz, mark in marks:
            if groups.count(self._group[path]) < 2:
                continue
            camera = self._cameras[path]
            at = _look(camera, xyz, self.offset(path))
            if at:
                height = camera[0][2] + self.offset(path)[2] - xyz[2]
                out[name, path] = math.dist(at, mark) * float(height) / camera[4]
        return out

    def _marks(self, project: Project) -> list:
        return [(p.name, path, (p.e, p.n, p.z), mark)
                for p in project.points if p.role != ROLE_OFF
                for path, mark in p.marks.items() if path in self._cameras]

    def _group_by_heading(self) -> None:
        headings = []
        for path, camera in self._cameras.items():
            facing = camera[2][:2]  # the picture's right-hand direction
            group = next((i for i, h in enumerate(headings) if float(h @ facing) > 0.7), None)
            if group is None:
                group = len(headings)
                headings.append(facing)
            self._group[path] = group

    def covers(self, photo: Photo, point: GroundPoint, slack: float = 0.03) -> bool:
        at = self.pixel(photo, point)
        return (at is not None
                and -slack * photo.width <= at[0] <= (1 + slack) * photo.width
                and -slack * photo.height <= at[1] <= (1 + slack) * photo.height)

    def _fit(self, project: Project) -> None:
        marks = self._marks(project)
        if not marks:
            return
        unit = UNITS[self.cs.unit]
        groups = sorted({self._group[path] for _, path, _, _ in marks})
        # How far the corrections are likely to be, so that one mark can't run off.
        sideways, between, upward = 5.0 / unit, 3.0 / unit, 10.0 / unit

        def residuals(x):
            flat = x[1:].reshape(-1, 2)
            out = [x[0] / upward, *(x[1:] / sideways), *((flat - flat.mean(0)).ravel() / between)]
            for _, path, xyz, mark in marks:
                i = groups.index(self._group[path])
                at = _look(self._cameras[path], xyz, np.array([*flat[i], x[0]]))
                out += [(at[0] - mark[0]) / 40, (at[1] - mark[1]) / 40] if at else [50, 50]
            return np.array(out)

        x = least_squares(residuals, np.zeros(1 + 2 * len(groups)), loss="soft_l1").x
        flat = x[1:].reshape(-1, 2)
        self._offsets = {g: np.array([*flat[i], x[0]]) for i, g in enumerate(groups)}
        self._offset_unmarked = np.array([*flat.mean(0), x[0]])


def _look(camera, xyz, offset) -> tuple[float, float] | None:
    centre, forward, right, down, focal, width, height = camera
    ray = np.asarray(xyz) - (centre + offset)
    depth = float(ray @ forward)
    if depth <= 0:
        return None
    return (width / 2 + focal * float(ray @ right) / depth,
            height / 2 + focal * float(ray @ down) / depth)


def _aligned(project: Project) -> dict[str, tuple]:
    """Cameras as alignment found them: (rotation, centre, lens, origin, unit)."""
    results = project.results
    if not results.model or project.crs.is_local:
        return {}
    unit = UNITS[project.crs.unit]
    origin = np.array(results.model["origin"])
    lenses = np.array(results.model["lenses"])
    path = {p.path.replace("\\", "/").rsplit("/", 1)[-1]: p.path for p in project.photos}
    return {path[c.photo]: (np.array(c.rotation).reshape(3, 3), (np.array(c.computed) - origin) * unit,
                            lenses[c.lens], origin, unit)
            for c in results.cameras if c.rotation and c.photo in path}


def _exact(camera, xyz) -> tuple[float, float] | None:
    R, C, lens, origin, unit = camera
    X = (np.asarray(xyz) - origin) * unit
    at = R @ (X - C)
    # Far outside the picture the lens formula folds back on itself.
    if at[2] <= 0 or math.hypot(at[0], at[1]) / at[2] > 1.2:
        return None
    uv = ba.see(R[None], C[None], lens[None], X[None])[0][0]
    return float(uv[0]), float(uv[1])


def _axes(yaw: float, pitch: float, roll: float):
    """Camera forward, right and down as east, north, up directions."""
    y, p, r = (math.radians(v) for v in (yaw, pitch, roll))
    forward = np.array([math.cos(p) * math.sin(y), math.cos(p) * math.cos(y), math.sin(p)])
    right = np.array([math.cos(y), -math.sin(y), 0.0])
    down = np.cross(forward, right)
    return forward, right * math.cos(r) + down * math.sin(r), down * math.cos(r) - right * math.sin(r)


def _grid_turn(cs, photo: Photo) -> float:
    """Degrees from a true bearing to a grid bearing near the flight."""
    e, n = crs_mod.from_lonlat(cs, [photo.lon, photo.lon], [photo.lat, photo.lat + 0.001])
    return math.degrees(math.atan2(e[1] - e[0], n[1] - n[0]))


def _read_missing(photo: Photo) -> None:
    try:
        read = photos_mod.read_photo(photo.path)
    except (OSError, ValueError):
        return
    photo.focal_35, photo.rel_alt = read.focal_35, read.rel_alt
