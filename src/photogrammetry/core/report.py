"""Accuracy and precision statistics computed from a project's results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import coverage, gpsshift
from .changes import as_calibrated
from .project import ROLE_CHECK, ROLE_CONTROL, ROLE_OFF, Project

PASS, WARN, FAIL, NONE = "pass", "warn", "fail", "none"


@dataclass
class Check:
    title: str
    status: str
    detail: str


@dataclass
class AxisStats:
    """Mean, standard deviation and RMS per axis, in project units."""

    count: int
    mean: np.ndarray
    sigma: np.ndarray
    rms: np.ndarray


@dataclass
class PointRow:
    name: str
    error: np.ndarray  # computed minus surveyed
    images: int
    reprojection_px: float | None


def suspects(project: Project) -> list[str]:
    """Photo clicks and survey points that disagree with the rest, worst first."""
    project = as_calibrated(project)
    found = []
    results = project.results.points
    misses = [m for r in results.values() for m in r.marks.values()]
    if not misses:
        return found
    usual = float(np.median(misses))
    for name, r in results.items():
        if len(r.marks) >= 3:
            photo, miss = max(r.marks.items(), key=lambda item: item[1])
            if miss > max(4.0, 4 * usual):
                found.append((miss / max(4.0, 4 * usual),
                              f"Point {name}: the click on {photo} is {miss:.1f} px from the "
                              f"others. Check that mark."))
    used = [p for p in project.points if p.role != ROLE_OFF and p.name in results]
    if len(used) >= 5 and project.results.gsd:
        error = np.array([p.off(results[p.name].computed) for p in used])
        middle = [np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.0 for c in error.T]
        away = error - middle
        for part, what in ((np.hypot(away[:, 0], away[:, 1]), "position"),
                           (np.abs(away[:, 2]), "height")):
            known = part[np.isfinite(part)]
            if not len(known):
                continue
            limit = max(4 * 1.48 * float(np.median(known)), 5 * project.results.gsd)
            for p, value in zip(used, part):
                if value > limit:
                    found.append((value / limit,
                                  f"Point {p.name}: its {what} is {value:.2f} {project.crs.unit} "
                                  f"off what the other points agree on. Check the survey value "
                                  f"and its marks."))
    return [text for _, text in sorted(found, reverse=True)]


def _number(value: float) -> str:
    return "–" if np.isnan(value) else f"{value:.3f}"


def axis_stats(errors) -> AxisStats | None:
    """nan marks a half a point doesn't use; an axis nothing uses comes out nan."""
    a = np.asarray(errors, float).reshape(-1, 3)
    if len(a) == 0:
        return None
    used = np.isfinite(a)
    n = used.sum(0)

    def mean(v):
        return np.where(n, np.where(used, v, 0.0).sum(0) / np.maximum(n, 1), np.nan)

    middle = mean(a)
    return AxisStats(len(a), middle, np.sqrt(mean((a - middle) ** 2)), np.sqrt(mean(a ** 2)))


def horizontal_rms(s: AxisStats) -> float:
    return float(np.hypot(s.rms[0], s.rms[1]))


def rms_off(project: Project, role: str) -> tuple[float | None, float | None]:
    """(horizontal, vertical) RMS of the points of one role, each over the points that use it."""
    rows = [p.off(project.results.points[p.name].computed) for p in project.points
            if p.role == role and p.name in project.results.points]
    flat = [x * x + y * y for x, y, _ in rows if x == x]
    tall = [z * z for _, _, z in rows if z == z]
    return tuple(float(np.sqrt(np.mean(v))) if v else None for v in (flat, tall))


def rms_3d(project: Project, role: str) -> float | None:
    """3D RMS over points of one role; a half that isn't used adds nothing."""
    flat, tall = rms_off(project, role)
    if flat is None and tall is None:
        return None
    return float(np.hypot(flat or 0.0, tall or 0.0))


def point_rows(project: Project, role: str) -> list[PointRow]:
    project = as_calibrated(project)
    rows = []
    for p in project.points:
        r = project.results.points.get(p.name)
        if p.role == role and r:
            rows.append(PointRow(p.name, np.array(p.off(r.computed)),
                                 r.images, r.reprojection_px))
    return rows


def _located(project: Project):
    return [c for c in project.results.cameras if c.calibrated and c.initial and c.computed]


def camera_errors(project: Project) -> np.ndarray:
    """Initial minus computed position for each calibrated, geolocated image."""
    return np.array([np.subtract(c.initial, c.computed) for c in _located(project)]).reshape(-1, 3)


def geolocation_variance(project: Project, bins: int = 6):
    """Percent of images per error interval and axis.

    Intervals split -3 to +3 times the largest RMS, with open-ended outer rows.
    Returns (edges, percentages[interval, axis]) or None.
    """
    err = camera_errors(project)
    if len(err) == 0:
        return None
    limit = 3 * float(np.sqrt((err**2).mean(0)).max()) or 1.0
    inner = np.linspace(-limit, limit, bins + 1)
    edges = np.concatenate([[-np.inf], inner, [np.inf]])
    pct = np.column_stack([np.histogram(err[:, k], edges)[0] for k in range(3)]) * 100 / len(err)
    return edges, pct


def relative_variance(project: Project) -> np.ndarray | None:
    """Percent of images whose error is within 1, 2 and 3 times its stated accuracy."""
    cams = [c for c in _located(project) if c.acc_h and c.acc_v]
    if not cams:
        return None
    ratio = np.array([np.abs(np.subtract(c.initial, c.computed)) / (c.acc_h, c.acc_h, c.acc_v)
                      for c in cams])
    return np.array([(ratio <= k).mean(0) * 100 for k in (1, 2, 3)])


def uncertainties(project: Project):
    """(mean, sigma) of camera position and orientation uncertainty, or None."""
    cams = [c for c in project.results.cameras if c.calibrated and c.sigma_xyz and c.sigma_opk]
    if not cams:
        return None
    a = np.array([[*c.sigma_xyz, *c.sigma_opk] for c in cams])
    return a.mean(0), a.std(0)


def quality_checks(project: Project) -> list[Check]:
    project = as_calibrated(project)
    r, unit = project.results, project.crs.unit
    total = len(r.cameras)
    if not total:
        return []
    out = []
    calibrated = sum(c.calibrated for c in r.cameras)
    share = calibrated / total
    out.append(Check("Calibrated images",
                     PASS if share >= 0.95 else WARN if share >= 0.6 else FAIL,
                     f"{calibrated} of {total} images calibrated ({share:.0%})"))
    located = sum(c.initial is not None for c in r.cameras)
    out.append(Check("Geolocated images", PASS if located == total else WARN,
                     f"{located} of {total} images have an initial position"))
    if r.reprojection_px is not None:
        out.append(Check("Reprojection error",
                         PASS if r.reprojection_px <= 1 else WARN if r.reprojection_px <= 2 else FAIL,
                         f"{r.reprojection_px:.2f} px mean"))
    if r.focal_initial_px and r.focal_optimized_px:
        change = abs(r.focal_optimized_px / r.focal_initial_px - 1)
        out.append(Check("Camera optimization",
                         PASS if change <= 0.05 else WARN if change <= 0.2 else FAIL,
                         f"{change:.2%} difference between initial and optimized focal length"))
    if odd := suspects(project):
        out.append(Check("Marks and survey points", WARN, " ".join(odd[:4])))
    control = point_rows(project, ROLE_CONTROL)
    s = axis_stats([x.error for x in control])
    enough = min((sum(np.isfinite(x.error[k]) for x in control) for k in (0, 2)), default=0)
    status = PASS if enough >= 3 else WARN
    if s and r.gsd:  # enough points is not enough: they must also fit
        worst = float(np.fmax(horizontal_rms(s), s.rms[2]))
        if worst > 6 * r.gsd:
            status = FAIL
        elif worst > 3 * r.gsd:
            status = WARN
    out.append(Check("Ground control", status,
                     f"{len(control)} control points"
                     + (f", RMSE {_number(horizontal_rms(s))} {unit} horizontal, "
                        f"{_number(s.rms[2])} {unit} vertical" if s else "; at least 3 are needed")
                     + (f" (target: within 3 x GSD, {3 * r.gsd:.3f} {unit})" if s and r.gsd else "")))
    check = point_rows(project, ROLE_CHECK)
    s = axis_stats([x.error for x in check])
    if s is None:
        out.append(Check("Check points", WARN,
                         "No check points, so accuracy hasn't been independently verified"))
    else:
        status, limit = NONE, ""
        if r.gsd:
            worst = float(np.fmax(horizontal_rms(s), s.rms[2]))
            status = PASS if worst <= 3 * r.gsd else WARN if worst <= 6 * r.gsd else FAIL
            limit = f" (target: within 3 x GSD, {3 * r.gsd:.3f} {unit})"
        status, why = with_concerns(status, coverage.of(project))
        out.append(Check("Check points", status,
                         f"{len(check)} check point{'' if len(check) == 1 else 's'}, RMSE {_number(horizontal_rms(s))} {unit} horizontal, "
                         f"{_number(s.rms[2])} {unit} vertical{limit}{why}"))
    if (shift := gpsshift.assess(project)) and (shift.large_horizontal or shift.large_height):
        parts = ([f"{shift.horizontal:.2f} {unit} horizontal"] if shift.large_horizontal else []) + (
            [f"{shift.unexplained:+.2f} {unit} of height the geoid doesn't explain"]
            if shift.large_height else [])
        out.append(Check("GPS shift", WARN, "Photo GPS is unusually far from control: "
                         + " and ".join(parts) + ". See GPS Shift below."))
    if shift and (note := gpsshift.height_note(project, shift)):
        out.append(Check("Photo heights", NONE, note + " See GPS Shift below."))
    return out


def with_concerns(status: str, why: list[str]) -> tuple[str, str]:
    """A result and the words to add to it, when the check points may not speak for the site.
    That is never a failure, but not a plain pass either."""
    if not why:
        return status, ""
    return WARN if status in (PASS, NONE) else status, ". Check point coverage: " + "; ".join(why)
