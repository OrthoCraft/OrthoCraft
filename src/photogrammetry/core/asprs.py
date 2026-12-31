"""Tested accuracy from check points, by the ASPRS Positional Accuracy Standards, Edition 2.

Section numbers are those of the 2023 text. The wording of the statements is that of
Version 2 (2024). Everything here is in centimetres unless it says otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .changes import DENSE_STALE, as_calibrated
from .project import ROLE_CHECK, UNITS, GroundPoint, Project

SETTING = "asprs_classes"  # {"h": cm, "v": cm}: the accuracy classes aimed for
ENOUGH = 30  # check points the standard calls for (7.13)
# What a point's accuracy is until someone enters it; 0.05 is what older projects started with.
STARTING = (GroundPoint("", 0, 0, 0).acc_h, 0.05)
STANDARD = ("ASPRS Positional Accuracy Standards for Digital Geospatial Data, "
            "Edition 2, Version 2 (2024)")


@dataclass
class Tested:
    """One direction, horizontal or vertical."""

    count: int
    fit: float  # first component: the product against the check points
    survey: float  # second component: the survey of the check points
    target: float | None  # accuracy class
    concerns: list[str] = field(default_factory=list)

    @property
    def rmse(self) -> float:
        return math.hypot(self.fit, self.survey)  # 7.11.3 and 7.11.4

    @property
    def meets(self) -> bool | None:
        return None if self.target is None else self.rmse <= self.target


@dataclass
class Assessment:
    # point, E, N and Z off in project units; None for a half the point doesn't use
    rows: list[tuple[str, float | None, float | None, float | None]]
    horizontal: Tested | None = None
    vertical: Tested | None = None
    from_cloud: bool = False  # heights come from the dense cloud, not the alignment
    stale_cloud: bool = False
    held: list[str] = field(default_factory=list)  # check points the alignment used as control
    starting: bool = False  # every survey accuracy is still the value the app started with

    @property
    def rmse_3d(self) -> float | None:
        if self.horizontal is None or self.vertical is None:
            return None
        return math.hypot(self.horizontal.rmse, self.vertical.rmse)  # 7.5


def classes(project: Project) -> dict[str, float | None]:
    saved = project.settings.get(SETTING) or {}
    return {key: saved.get(key) for key in ("h", "v")}


def set_class(project: Project, key: str, value: float | None) -> None:
    project.settings[SETTING] = {**classes(project), key: value}


def _concerns(names, errors: dict[str, np.ndarray], survey: float,
              target: float | None) -> list[str]:
    """What the standard wants looked into. errors: centimetres, by axis."""
    if target is None:
        return []
    out = []
    if survey > target / 2:  # 7.12
        out.append(f"The survey accuracy of the check points, {survey:.2f} cm, should be at most "
                   f"half the class, {target / 2:.2f} cm.")
    for axis, values in errors.items():
        mean = float(np.mean(values))
        if abs(mean) > target / 4:  # 7.2
            out.append(f"The mean error in {axis}, {mean:+.2f} cm, is over 25% of the class. "
                       "Look for a constant shift.")
        for name, value in zip(names, values):
            if abs(value) > 3 * target:  # 7.2
                out.append(f"Point {name} is {value:+.2f} cm off in {axis}, over 3 times the "
                           "class. The standard treats this as a blunder to investigate.")
    return out


def assess(project: Project, cloud: dict[str, float | None] | None = None) -> Assessment:
    """cloud: the dense cloud's height at each surveyed point, if there is a dense cloud."""
    cm = UNITS[project.crs.unit] * 100
    role = {p.name: p.role for p in project.points}
    project = as_calibrated(project)
    stale = cloud is not None and bool(project.settings.get(DENSE_STALE))
    used, found, held = project.results.used, [], []
    for p in project.points:
        result = project.results.points.get(p.name)
        if result is None:
            continue
        if p.role != ROLE_CHECK:
            # Marked Check since, but fitted to: not an independent check.
            if role.get(p.name) == ROLE_CHECK and used.get(p.name):
                if used[p.name]["at"][0] == "control":
                    held.append(p.name)
            continue
        e, n, z = p.off(result.computed)  # nan for a half the point doesn't use
        if cloud is not None:
            height = cloud.get(p.name)
            z = None if height is None or stale or not p.uses_height else height - p.z
        e, n, z = (None if v is None or v != v else float(v) for v in (e, n, z))
        found.append((p, e, n, z))
    out = Assessment([(p.name, e, n, z) for p, e, n, z in found], from_cloud=cloud is not None,
                     stale_cloud=stale, held=held)
    if not found:
        return out
    out.starting = all(p.acc_h == p.acc_v and p.acc_h in STARTING for p, *_ in found)
    target = classes(project)

    def tested(points, errors, accuracy, goal) -> Tested:
        errors = {axis: np.array(v) * cm for axis, v in errors.items()}
        fit = math.sqrt(sum(float(np.mean(v ** 2)) for v in errors.values()))
        survey = float(np.sqrt(np.mean(np.square(accuracy)))) * cm
        return Tested(len(points), fit, survey, goal,
                      _concerns([p.name for p in points], errors, survey, goal))

    flat = [x for x in found if x[0].uses_position]
    if flat:
        out.horizontal = tested([x[0] for x in flat],
                                {"easting": [x[1] for x in flat], "northing": [x[2] for x in flat]},
                                # Acc. H is in each of easting and northing; RMSE_H combines them.
                                [x[0].acc_h * math.sqrt(2) for x in flat], target["h"])
    high = [x for x in found if x[3] is not None]
    if high:
        out.vertical = tested([x[0] for x in high], {"height": [x[3] for x in high]},
                              [x[0].acc_v for x in high], target["v"])
    return out


def statistics(rows) -> list[tuple[str, list[float | None]]]:
    """The figures the standard asks for with a class (7.15), per axis in project units."""
    axes = [np.array([r[k] for r in rows if r[k] is not None]) for k in (1, 2, 3)]
    parts = (("Maximum", np.max, 1), ("Minimum", np.min, 1), ("Mean", np.mean, 1),
             ("Median", np.median, 1), ("Standard deviation", lambda a: np.std(a, ddof=1), 2),
             ("RMSE", lambda a: np.sqrt(np.mean(a ** 2)), 1))
    return [(name, [float(work(a)) if len(a) >= least else None for a in axes])
            for name, work, least in parts]


def statement(tested: Tested, vertical: bool, of: str) -> str | None:
    """The standard's own wording (HTML), or None where it can't truthfully be said.

    of: what was tested, such as "This data set".
    """
    if not tested.meets:
        return None
    sign = f"RMSE<sub>{'V' if vertical else 'H'}</sub>"
    kind = "Vertical" if vertical else "Horizontal Positional"
    group = f"{tested.target:g} cm {sign} {kind} Accuracy Class"
    if tested.count >= ENOUGH:
        result = ("The Non-Vegetated Vertical Accuracy (NVA) was found to be" if vertical else
                  "The tested horizontal positional accuracy was found to be")
        return (f"{of} was tested to meet {STANDARD} for a {group}. "
                f"{result} {sign} = {tested.rmse:.2f} cm.")
    return (f"{of} was tested as required by {STANDARD}. Although the Standards call for a minimum "
            f"of thirty (30) checkpoints, this test was performed using ONLY {tested.count} "
            f"checkpoint{'' if tested.count == 1 else 's'}. This data set was produced to meet a "
            f"{group}. The tested {'vertical' if vertical else 'horizontal'} positional accuracy "
            f"was found to be {sign} = {tested.rmse:.2f} cm using the reduced number of "
            f"checkpoints{' in the NVA tested area' if vertical else ''}.")
