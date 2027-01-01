"""What Share Camera sends, and where. Nothing goes anywhere until the person submits the form."""

from __future__ import annotations

from urllib.parse import quote

from . import lenses, report
from .project import ROLE_CHECK, Project

# The form's pre-filled link, with {camera}, {k1} and so on where each value goes (the braces
# may be URL-encoded). Share Camera stays hidden while this is empty.
FORM = ("https://docs.google.com/forms/d/e/"
        "1FAIpQLSdkEqyJ4qhmTATpXmNEpqtWBn3RopBUiKJR_6oBepbfTNbe6Q/viewform?usp=pp_url"
        "&entry.624170613={camera}"
        "&entry.587854637={lens}"
        "&entry.1001719668={focal_mm}"
        "&entry.1902199752={width}"
        "&entry.671382393={height}"
        "&entry.1105322928={focal_px}"
        "&entry.412419346={cx}"
        "&entry.23029251={cy}"
        "&entry.981136368={k1}"
        "&entry.687463945={k2}"
        "&entry.1460192323={k3}"
        "&entry.994043126={p1}"
        "&entry.1274876962={p2}"
        "&entry.1252583684={reprojection_px}"
        "&entry.1820596529={check_error}")
# What is sent, in the form's order.
FIELDS = ("camera", "lens", "focal_mm", "width", "height", "focal_px", "cx", "cy", "k1", "k2",
          "k3", "p1", "p2", "reprojection_px", "check_error")


def values(project: Project) -> list[dict]:
    """Camera, lens values and error numbers for each lens: no photos, places, serials or
    names. Empty when there is nothing of this person's own to share."""
    unit = project.crs.unit
    flat, tall = report.rms_off(project, ROLE_CHECK)
    check = ", ".join(f"{name} {v:.3f} {unit}" for name, v in
                      (("horizontal", flat), ("vertical", tall)) if v is not None)
    error = project.results.reprojection_px
    return [{**row, "lens": f"{row['focal_mm']:g} mm",
             "reprojection_px": "" if error is None else f"{error:.3f}", "check_error": check}
            for photo, _, row in lenses.solved(project) if not lenses.from_list(photo, row)]


def text(found: dict) -> str:
    return "\n".join(f"{name}: {found[name]}" for name in FIELDS)


def link(found: dict, form: str = "") -> str:
    out = form or FORM
    for name in FIELDS:
        word = quote(str(found[name]), safe="")
        out = out.replace("{" + name + "}", word).replace("%7B" + name + "%7D", word)
    return out
