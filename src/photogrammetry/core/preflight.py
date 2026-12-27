"""Things worth fixing before a long run."""

from __future__ import annotations

from pathlib import Path

from .options import CalibrationOptions
from .photos import unfixed
from .project import ROLE_CHECK, ROLE_CONTROL, ROLE_OFF, Project


OBLIQUE = 35.0  # degrees from straight down


def method_problem(project: Project) -> str:
    """Why the chosen calibration method can't be used on these photos, or ""."""
    method = CalibrationOptions.of(project).pipeline
    photos = [p for p in project.photos if p.enabled]
    if not photos:
        return ""
    if method == "alternative":
        located = sum(p.geolocated for p in photos) / len(photos)
        if located < 0.75:
            return (f"Alternative needs at least 75% of the photos to have a GPS position; "
                    f"{located:.0%} do. Choose Standard.")
        # The gimbal's pitch is -90 when the camera points straight down.
        tilted = sum(p.pitch is not None and abs(p.pitch + 90) > OBLIQUE for p in photos)
        if tilted > 0.05 * len(photos):
            return (f"Alternative is for straight-down photos: {tilted / len(photos):.0%} are "
                    f"tilted more than {OBLIQUE:.0f} degrees (the limit is 5%). Choose Standard.")
    elif method == "accurate":
        without = sum(not p.geolocated or None in (p.yaw, p.pitch, p.roll) for p in photos)
        if without:
            return (f"Accurate Geolocation and Orientation needs a position and camera angles for "
                    f"every photo; {without} of {len(photos)} are missing them. Choose Standard.")
    return ""


def warnings(project: Project) -> list[str]:
    out = []
    if CalibrationOptions.of(project).internal == "none":
        out.append("Internals Confidence is Fixed, which holds lens values that haven't been "
                   "adjusted and can put heights off by a foot or more. Low is recommended.")
    photos = [p for p in project.photos if p.enabled]
    missing = sum(not Path(p.path).is_file() for p in photos)
    if missing:
        out.append(f"{missing} photos can't be found. Use Relink Photos on the Photos page.")
    unlocated = sum(not p.geolocated for p in photos)
    if unlocated:
        out.append(f"{unlocated} of {len(photos)} photos have no GPS position.")
    loose = len(unfixed(photos))
    if loose:
        out.append(f"{loose} of {len(photos)} photos have no RTK fix, whatever accuracy they claim. "
                   "Without control points the map could be off by a metre or more. High or Accurate "
                   "trust isn't applied to them.")
    on = {p.path for p in photos}
    used = [p for p in project.points if p.role != ROLE_OFF]
    seen = {p.name: sum(k in on for k in p.marks) for p in used}
    marked = [p for p in used if p.role == ROLE_CONTROL and seen[p.name] >= 2]
    control = len(marked)
    if control < 3:
        out.append(f"Only {control} control points are marked on 2 or more photos. Use at least 3.")
    else:
        for half, count in (("position", sum(p.uses_position for p in marked)),
                            ("height", sum(p.uses_height for p in marked))):
            if count < 3:
                out.append(f"Only {count} marked control points are used for {half}. "
                           "Use at least 3.")
    single = [p.name for p in used if seen[p.name] == 1]
    if single:
        out.append(f"Marked on only one photo: {', '.join(single)}. Mark each on 2 or more.")
    if not any(p.role == ROLE_CHECK and seen[p.name] >= 2 for p in used):
        out.append("No check point is marked, so the accuracy can't be verified independently.")
    return out
