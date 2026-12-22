"""Accuracy and precision statistics computed from a project's results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .project import ROLE_CHECK, ROLE_CONTROL, Project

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


def axis_stats(errors) -> AxisStats | None:
    a = np.asarray(errors, float).reshape(-1, 3)
    if len(a) == 0:
        return None
    return AxisStats(len(a), a.mean(0), a.std(0), np.sqrt((a**2).mean(0)))


def horizontal_rms(s: AxisStats) -> float:
    return float(np.hypot(s.rms[0], s.rms[1]))


def point_rows(project: Project, role: str) -> list[PointRow]:
    rows = []
    for p in project.points:
        r = project.results.points.get(p.name)
        if p.role == role and r:
            rows.append(PointRow(p.name, np.array(r.computed) - (p.e, p.n, p.z),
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
    control = point_rows(project, ROLE_CONTROL)
    s = axis_stats([x.error for x in control])
    out.append(Check("Ground control", PASS if len(control) >= 3 else WARN,
                     f"{len(control)} control points"
                     + (f", RMSE {horizontal_rms(s):.3f} {unit} horizontal, "
                        f"{s.rms[2]:.3f} {unit} vertical" if s else "; at least 3 are needed")))
    check = point_rows(project, ROLE_CHECK)
    s = axis_stats([x.error for x in check])
    if s is None:
        out.append(Check("Check points", WARN,
                         "No check points, so accuracy hasn't been independently verified"))
    else:
        status, limit = NONE, ""
        if r.gsd:
            worst = max(horizontal_rms(s), float(s.rms[2]))
            status = PASS if worst <= 3 * r.gsd else WARN if worst <= 6 * r.gsd else FAIL
            limit = f" (target: within 3 x GSD, {3 * r.gsd:.3f} {unit})"
        out.append(Check("Check points", status,
                         f"{len(check)} check points, RMSE {horizontal_rms(s):.3f} {unit} horizontal, "
                         f"{s.rms[2]:.3f} {unit} vertical{limit}"))
    return out
