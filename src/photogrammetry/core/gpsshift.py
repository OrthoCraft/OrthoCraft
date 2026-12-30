"""How far the photos' GPS positions sit from where control puts them.

The shift is photo GPS position minus the position control gives, already in the
project's unit. GPS heights are above the ellipsoid and control heights usually above
the geoid, so most of the height shift is expected. Only what is left counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import crs
from .photos import RTK_FIXED, unfixed
from .project import UNITS, Project

# Metres. Two systems both called right, such as WGS 84 and NAD 83, can differ by about 2 m.
LARGE_FIXED, LARGE_LOOSE = 3.0, 10.0


@dataclass
class Shift:
    east: float  # project units, like everything here but the place
    north: float
    height: float
    geoid: float | None  # height of the geoid above the ellipsoid at `at`, or None
    at: tuple[float, float] | None  # longitude, latitude where it was read
    applied: bool  # the geoid was already taken off the photo heights
    limit: float
    fixed: bool  # most photos have an RTK fix or a position as good

    @property
    def horizontal(self) -> float:
        return float(np.hypot(self.east, self.north))

    @property
    def expected(self) -> float | None:
        return 0.0 if self.applied else self.geoid

    @property
    def unexplained(self) -> float | None:
        return None if self.expected is None else self.height - self.expected

    @property
    def large_horizontal(self) -> bool:
        return self.horizontal > self.limit

    @property
    def large_height(self) -> bool:
        return self.unexplained is not None and abs(self.unexplained) > self.limit


NOTABLE = 0.3  # metres of unexplained height worth a word on fixed photos
POLE, POLE_SLACK = 1.8, 0.1  # a D-RTK 2 pole, metres


def height_note(project: Project, shift: Shift) -> str:
    """A word on a height shift too small to warn about but too large for RTK photos,
    such as a base pole left out. Empty when there is nothing to say."""
    unit = UNITS[project.crs.unit]
    off = shift.unexplained
    if not shift.fixed or off is None or shift.large_height or abs(off) * unit <= NOTABLE:
        return ""
    if not any(p.role == "control" and p.uses_height and p.name in project.results.points for p in project.points):
        return ""
    text = (f"The photo heights sit {abs(off):.2f} {project.crs.unit} "
            f"{'above' if off > 0 else 'below'} where control puts them, more than RTK photos "
            "usually do.")
    if abs(off * unit + POLE) <= POLE_SLACK:
        text += (" This matches the height of a D-RTK 2 pole (1.80 m) left out of the base "
                 "height.")
    return text + (" Control has taken it out of the results; without control it would be in "
                   "the heights.")


def assess(project: Project) -> Shift | None:
    r, cs = project.results, project.crs
    if not r.shift or cs.is_local:
        return None
    unit = UNITS[cs.unit]
    placed = [c.computed for c in r.cameras if c.calibrated and c.computed]
    applied = bool(cs.geoid if r.geoid is None else r.geoid)
    geoid, at = None, None
    if placed:
        at = crs.to_lonlat(cs, *np.mean(placed, axis=0)[:2])
        try:
            geoid = crs.geoid_height(*at, r.geoid or cs.geoid or crs.GEOID) / unit
        except ValueError:  # outside the grid, or no grid
            pass
    if cs.vertical == "Ellipsoid height":
        geoid = 0.0
    used = {c.photo for c in r.cameras if c.calibrated}
    photos = [p for p in project.photos if p.name in used and p.geolocated]
    loose = {p.path for p in unfixed(photos)}
    good = sum(p.path not in loose and (p.rtk_flag == RTK_FIXED or (p.acc_h or 9) <= 0.1)
               for p in photos)
    fixed = good > len(photos) / 2
    return Shift(*r.shift, geoid, at, applied, (LARGE_FIXED if fixed else LARGE_LOOSE) / unit, fixed)
