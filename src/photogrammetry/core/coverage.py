"""Whether the check points are enough, and spread well enough, to speak for the whole site.

Only check points are looked at. A ring of control says nothing about untested ground.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

ENOUGH = 5  # check points below which a good result is not a plain pass
NEAR = 0.5  # a check point speaks for ground this far away, times the side of a square site
SIDE = 0.6  # part of a side that must be far from every check point before it is named
BUNCHED = 1 / 3  # part of the site's length and width the check points should span
_SIDES = ("east", "north", "west", "south")


def concerns(points, site) -> list[str]:
    """Reasons the check points may not speak for the site. points: (n, 2) check points;
    site: (m, 2) places spread over it, such as where the photos were taken."""
    points, site = (np.asarray(a, float).reshape(-1, 2) for a in (points, site))
    if not len(points):
        return []
    out = []
    if len(points) < ENOUGH:
        out.append(f"only {len(points)} check point{'' if len(points) == 1 else 's'}, "
                   f"{ENOUGH} or more are better")
    if len(site) < 3:
        return out
    middle = (site.min(0) + site.max(0)) / 2
    _, _, axes = np.linalg.svd(site - site.mean(0), full_matrices=False)
    length, width = np.ptp(site @ axes.T, axis=0)
    if length <= 0:
        return out
    if len(points) > 1:
        along, across = np.ptp(points @ axes.T, axis=0)
        if along < BUNCHED * length and across < max(BUNCHED * width, 0.1 * length):
            out.append("they are bunched together in one part of the site")
        elif width > 0.3 * length and min(along / length, across / width) < BUNCHED:
            out.append("they are nearly in one line")
    try:
        area = ConvexHull(site).volume
    except QhullError:  # one straight flight line
        area = 0.0
    reach = max(NEAR * np.sqrt(area), 0.15 * length)
    far = np.min(np.linalg.norm(site[:, None] - points[None], axis=2), axis=1) > reach
    half = np.maximum(np.ptp(site, axis=0) / 2, 0.15 * length)
    x, y = ((site - middle) / half).T
    outer = np.hypot(x, y) > 0.35  # the middle belongs to no side
    side = np.round(np.degrees(np.arctan2(y, x)) / 90).astype(int) % 4
    bare = [name for k, name in enumerate(_SIDES)
            if (outer & (side == k)).any() and far[outer & (side == k)].mean() > SIDE]
    if len(bare) == 4:
        out.append("none near the edges of the site")
    elif bare:
        names = bare[0] if len(bare) == 1 else ", ".join(bare[:-1]) + " or " + bare[-1]
        out.append(f"none on the {names} side")
    return out


def of(project, names=None) -> list[str]:
    """The concerns for a project's check points, or for only those named."""
    spots = [(p.e, p.n) for p in project.points if p.role == "check"
             and (p.name in names if names is not None else p.name in project.results.points)]
    site = [c.computed[:2] for c in project.results.cameras if c.calibrated and c.computed]
    return concerns(spots, site)
