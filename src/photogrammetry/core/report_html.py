"""Render the accuracy report as HTML.

Qt's rich-text engine lays this out on screen and in the PDF, so the markup
stays within the subset it supports (tables, no flexbox).
"""

from __future__ import annotations

import base64
import io
import json
import math
from datetime import date, datetime
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .. import __version__
from . import asprs, deliverables, densereport, georef, report, report_art, thin
from .changes import DENSE_STALE, ORTHO_STALE
from .options import DENSITIES, ENGINES, CalibrationOptions
from .log import duration
from .preview import full_is_current, preview_is_current
from .project import UNITS, ROLE_CHECK, ROLE_CONTROL, Project
from .raster import Raster

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# One hue, light to dark, for overlap counts 1, 2, 3, 4, 5+.
OVERLAP_COLORS = ["#d6efd9", "#aad9b1", "#73bb83", "#3f9457", "#1c5c33"]
# Text and background of each result.
STATUS = {report.PASS: ("#0d5c1c", "#d7f0d9", "✓ Pass"),
          report.WARN: ("#7a4f00", "#ffedc2", "! Review"),
          report.FAIL: ("#96191b", "#fbdad6", "✕ Fail"),
          report.NONE: ("#4d5a51", "#eceeec", "– Not rated")}
HEAD_BG, STRIPE, BOLD_BG, PAPER = "#cde6d2", "#f3f9f3", "#e4f2e6", "#f5faf5"

WIDTH = report_art.WIDTH


def render(project: Project, progress=lambda f: None) -> str:
    r, crs = project.results, project.crs
    parts = [f"""<html><head><title>{escape(project.name)}</title><style>
body {{ font-family: 'Segoe UI', Arial; font-size: 10pt; color: {INK}; }}
h2 {{ margin-top: 20px; margin-bottom: 8px; }}
h3 {{ margin-top: 12px; margin-bottom: 6px; }}
p.note {{ color: {MUTED}; }}
th {{ color: #1f4a32; font-weight: 600; text-align: left; }}
</style></head><body>"""]
    add = parts.append
    add("<p align='center'>" + report_art.banner(
        project.name, "Accuracy and Precision Report",
        f"{date.today():%B} {date.today().day}, {date.today().year}  ·  {crs.name}") + "</p>")
    if r.simulated:
        add(_callout("<b>Simulated data.</b> Generated to demonstrate the software. "
                     "These are not survey results."))
    if not r.cameras:
        add(_note("There are no results to report yet. This report fills in after the photos "
                  "are aligned."))
        add(_table(["", ""], [["Photos imported", str(len(project.photos))],
                              ["Photos with GPS", str(sum(p.geolocated for p in project.photos))],
                              ["Ground points", str(len(project.points))],
                              ["Coordinate system", crs.name],
                              ["App version", __version__]]))
        add("</body></html>")
        return "".join(parts)

    u = crs.unit
    calibrated = [c for c in r.cameras if c.calibrated]
    add(_heading("Summary"))
    add(_tiles(project))
    epsg = f" (EPSG:{crs.epsg})" if crs.epsg else ""
    rows = [["Coordinate system", escape(crs.name) + epsg],
            ["Vertical datum", escape(georef.vertical_name(crs)) + (f" ({crs.geoid} applied to photo heights)"
                                                        if crs.geoid else "")], ["Unit", u]]
    rows.append(["App version", __version__])
    if r.gsd:
        rows.append(["Ground sampling distance", f"{r.gsd:.3f} {u}"])
    if r.area:
        rows.append(["Area covered", f"{r.area:,.0f} sq {u}"])
    if r.tie_points:
        rows.append(["Tie points", f"{r.tie_points:,}"])
    add(_table(["", ""], rows))

    dense = densereport.read(project, progress)
    checks = report.quality_checks(project)
    if dense is not None:
        checks.append(_dense_check(project, dense))
    add(_heading("Quality check"))
    add(_table(["Check", "Result", "Detail"],
               [[f"<b>{c.title}</b>", _Pill(c.status), escape(c.detail)] for c in checks]))

    add(_asprs(project, dense))

    if CalibrationOptions.of(project).ortho_preview:
        add(_heading("Preview"))
        add(_preview(project))

    add(_heading("Image calibration details"))
    located = sum(c.initial is not None for c in r.cameras)
    add(_table(["", "Images"], [
        ["Total", str(len(r.cameras))], ["Calibrated", str(len(calibrated))],
        ["Geolocated", str(located)],
        ["Not calibrated", ", ".join(escape(c.photo) for c in r.cameras if not c.calibrated) or "None"],
    ]))

    add(_heading("Initial image positions"))
    add(_figure(_initial_positions(project)))
    add(_heading("Computed image positions"))
    add(_figure(_computed_positions(project)))
    add(_note("Lines run from the initial to the computed position, "
              f"exaggerated {_exaggeration(project):,.0f} times."))

    add(_heading("Camera position and orientation uncertainties"))
    unc = report.uncertainties(project)
    if unc:
        mean, sigma = unc
        head = ["", f"E ({u})", f"N ({u})", f"Z ({u})", "Omega (deg)", "Phi (deg)", "Kappa (deg)"]
        fmt = ["{:.4f}"] * 6
        add(_table(head, [["Mean", *(f.format(v) for f, v in zip(fmt, mean))],
                          ["Sigma", *(f.format(v) for f, v in zip(fmt, sigma))]]))
    else:
        add(_note("Not available."))

    add(_heading("Camera overlap"))
    add(_figure(_overlap(project)) if project.products.overlap else _note("Not available."))

    add(_heading("Geolocation"))
    for role, title in ((ROLE_CONTROL, "Ground control points"), (ROLE_CHECK, "Check points")):
        add(_subheading(title))
        add(_points(project, role))

    add(_subheading("Geolocation variance"))
    var = report.geolocation_variance(project)
    if var:
        edges, pct = var
        rows = [[_interval(a, b, crs.decimals), *(f"{v:.1f}" for v in row)]
                for a, b, row in zip(edges[:-1], edges[1:], pct)]
        s = report.axis_stats(report.camera_errors(project))
        d = crs.decimals
        for label, vals in (("Mean", s.mean), ("Sigma", s.sigma), ("RMS error", s.rms)):
            rows.append([f"<b>{label} ({u})</b>", *(f"<b>{v:.{d}f}</b>" for v in vals)])
        add(_table([f"Error interval ({u})", "E (% of images)", "N (% of images)",
                    "Z (% of images)"], rows))
        add(_note("Error is the initial position minus the computed position."))
    else:
        add(_note("Not available."))

    add(_subheading("Relative geolocation variance"))
    rel = report.relative_variance(project)
    if rel is not None:
        add(_table(["Error within", "E (% of images)", "N (% of images)", "Z (% of images)"],
                   [[f"{k} x stated accuracy", *(f"{v:.1f}" for v in row)]
                    for k, row in enumerate(rel, 1)]))
        add(_note("If stated accuracies are realistic, about 68%, 95% and 99.7% "
                  "of images fall within 1, 2 and 3 times."))
    else:
        add(_note("Not available. The photos have no stated position accuracy."))
    if dense is not None:
        add(_dense(project, dense))
    add(_deliverables(project))
    add("</body></html>")
    return "".join(parts)


def _asprs(project: Project, dense) -> str:
    """Tested accuracy the way the ASPRS standard has it reported."""
    u, d = project.crs.unit, project.crs.decimals
    out = [_heading("ASPRS Accuracy Statement", "asprs")]
    a = asprs.assess(project, None if dense is None else dense.heights)
    if a.held:
        out.append(_callout(f"Left out of this test: {escape(', '.join(a.held))}. The alignment used "
                            "them as control, so they aren't independent. Re-optimize to test "
                            "them as check points."))
    if a.horizontal is None:
        out.append(_note("Accuracy was not tested, because there are no independent check points "
                         "with results."))
        return "".join(out)
    if a.stale_cloud:
        out.append(_callout("The calibration changed after the dense cloud was made, so vertical "
                            "accuracy isn't stated. Run Dense Point Cloud again."))

    if not project.results.simulated:
        for t, name, vertical in ((a.horizontal, "horizontal", False),
                                  (a.vertical, "vertical", True)):
            if t is None:
                continue
            measured = vertical and a.from_cloud
            words = asprs.statement(t, vertical, "This data set" if measured else
                                    "The photo alignment of this data set")
            if words:
                out.append(_block(f"<b>{name.title()}.</b> {words}", BOLD_BG))
            elif t.target is None:
                out.append(_note(f"No {name} statement: no {name} accuracy class was set."))
            else:
                out.append(_callout(f"<b>No {name} statement.</b> The tested {t.rmse:.2f} cm does "
                                    f"not meet the {t.target:g} cm class."))

    cm = UNITS[u] * 100
    both = lambda v: f"{v:.2f} cm ({v / cm:.{d}f} {u})"
    body = []
    for t, name in ((a.horizontal, "Horizontal"), (a.vertical, "Vertical")):
        if t:
            status = {None: report.NONE, True: report.PASS, False: report.FAIL}[t.meets]
            body.append([name, str(t.count), both(t.fit), both(t.survey), f"<b>{both(t.rmse)}</b>",
                         "Not set" if t.target is None else f"{t.target:g} cm", _Pill(status)])
    if a.rmse_3d is not None:
        body.append(["3D", "", "", "", f"<b>{both(a.rmse_3d)}</b>", "", ""])
    out.append(_table(["", "Check points", "Fit to check points", "Survey accuracy",
                       "Tested RMSE", "Class", "Result"], body))
    concerns = [c for t in (a.horizontal, a.vertical) if t for c in t.concerns]
    if concerns:
        out.append(_callout("<br>".join(escape(c) for c in concerns)))
    if a.starting:
        out.append(_callout(f"The survey accuracy of every check point is still the starting value, "
                            f"{asprs.STARTING:g} {u}. Enter what the survey achieved under Acc. H "
                            "and Acc. V on the Control Points page."))

    out.append(_subheading("Errors at the check points"))
    show = lambda v, sign="+": "–" if v is None else f"{v:{sign}.{d}f}"
    rows = [[escape(name), show(e), show(n), show(z)] for name, e, n, z in a.rows]
    for name, values in asprs.statistics(a.rows):
        sign = "" if name in ("Standard deviation", "RMSE") else "+"
        rows.append([f"<b>{name}</b>", *(f"<b>{show(v, sign)}</b>" for v in values)])
    out.append(_table(["Check point", f"Error E ({u})", f"Error N ({u})", f"Error Z ({u})"], rows))
    out.append(_note(
        "Tested RMSE combines the fit to the check points with the accuracy of their survey. "
        "Control points are not used. "
        + ("Heights are measured on the dense point cloud. " if a.from_cloud else
           "Heights come from the photo alignment, not from a finished surface. ")
        + "Horizontal errors come from the photo alignment. The standard asks for them to be "
          "measured on the finished product, so check the orthomosaic too. Vertical accuracy "
          "assumes the check points are on open ground."))
    return "".join(out)


def _dense_check(project: Project, dense) -> report.Check:
    """The cloud's heights against the surveyed ones, rated like the check points."""
    unit, gsd = project.crs.unit, project.results.gsd
    rows = densereport.height_rows(project, dense)
    check = densereport.rms(rows, ROLE_CHECK)
    title = "Dense cloud heights"
    if check is None:
        control = densereport.rms(rows, ROLE_CONTROL)
        if control is None:
            return report.Check(title, report.WARN, "No surveyed points with cloud around them")
        return report.Check(title, report.WARN,
                            f"{control[0]} control points, RMSE {control[1]:.3f} {unit} vertical. "
                            "Not an independent check: there are no check points")
    n, worst = check
    status, limit = report.NONE, ""
    if gsd:
        status = (report.PASS if worst <= 3 * gsd else
                  report.WARN if worst <= 6 * gsd else report.FAIL)
        limit = f" (target: within 3 x GSD, {3 * gsd:.3f} {unit})"
    return report.Check(title, status,
                        f"{n} check points, RMSE {worst:.3f} {unit} vertical{limit}")


def _dense(project: Project, dense) -> str:
    u, d = project.crs.unit, project.crs.decimals
    out = [_heading("Dense point cloud", "dense")]
    if project.settings.get(DENSE_STALE):
        out.append(_callout("The calibration changed after this cloud was made. "
                            "Run Dense Point Cloud again."))
    rows = [["Points", f"{dense.points:,}"],
            ["Average density", f"{dense.mean_density:,.{0 if dense.mean_density >= 10 else 1}f} "
                                f"points per sq {u}"],
            ["Average spacing", f"{dense.spacing:.2f} {u}"],
            ["Area covered", f"{dense.area:,.0f} sq {u}"]]
    if dense.removed is not None:
        share = dense.removed / max(dense.removed + dense.points, 1)
        rows.append(["Noise points removed", f"{dense.removed:,} ({share:.1%})"])
    used = _dense_settings(project.settings.get("dense_used"))
    if used:
        rows.append(["Settings", used])
    made = datetime.fromisoformat(dense.finished)
    when = f"{made:%B} {made.day}, {made.year} at {made.hour % 12 or 12}:{made:%M %p}"
    if dense.seconds:
        rows.append(["Processing time", f"{duration(dense.seconds)}, finished {when}"])
    else:
        rows.append(["Finished", when])
    out.append(_table(["", ""], rows))
    out.append(_thinning(project, dense))
    out.append(_subheading(f"Point density (points per sq {u})"))
    out.append(_figure(_density(project, dense)))
    out.append(_note("White areas inside the site have no points."))

    out.append(_subheading("Heights at surveyed points"))
    heights = densereport.height_rows(project, dense)
    if not heights:
        out.append(_note("There are no control or check points with an elevation."))
        return "".join(out)
    body = [[escape(p.name), "Control" if p.role == ROLE_CONTROL else "Check", f"{p.z:.{d}f}",
             "–" if z is None else f"{z:.{d}f}", "–" if x is None else f"{x:+.{d}f}"]
            for p, z, x in heights]
    for role, name in ((ROLE_CONTROL, "control"), (ROLE_CHECK, "check")):
        found = densereport.rms(heights, role)
        if found:
            body.append([f"<b>RMS error, {name}</b>", "", "", "", f"<b>{found[1]:.{d}f}</b>"])
    out.append(_table(["Point", "Type", f"Surveyed Z ({u})", f"Cloud Z ({u})",
                       f"Difference ({u})"], body))
    out.append(_note("Difference is the cloud height minus the surveyed height."))
    return "".join(out)


def _thinning(project: Project, dense) -> str:
    """What thinning took out of the cloud, to show nothing that matters went with it."""
    u, d = project.crs.unit, project.crs.decimals
    try:
        made = json.loads(thin.record_path(project.products.dense).read_text())
    except (OSError, ValueError):
        return _subheading("Thinning") + _note("No thinning record: thinning was off, or the "
                                               "cloud was made before records were kept.")
    share = lambda n: f"{n:,} ({n / max(made['before'], 1):.1%})"
    squares = max(made["ground_squares"], 1)
    rows = [["Points before", f"{made['before']:,}"], ["Points kept", share(made["after"])],
            ["Dropped on flat surfaces", share(made["flat_dropped"])],
            ["Dropped in vegetation", share(made["vegetation_dropped"])],
            ["Spacing kept on flat surfaces", f"{made['widest_spacing'] / UNITS[u]:.2f} {u}"],
            ["Ground squares left empty", f"{made['lost_squares']:,} of {made['ground_squares']:,}"],
            [f"Squares whose top fell or bottom rose over {thin.STEP / UNITS[u]:.2f} {u}",
             f"{made['changed_squares']:,} ({made['changed_squares'] / squares:.2%})"],
            ["Area boundary", "Drawn outline used" if made.get("area_outlines") else "None"]]
    out = [_subheading("Thinning"), _table(["", ""], rows),
           _note(f"Ground squares are {thin.GROUND / UNITS[u]:.2f} {u} across.")]
    if made["marks"]:
        body = [[escape(name), f"{old:,}", f"{new:,}",
                 "–" if a is None or b is None else f"{b - a:+.{d}f}"]
                for name, old, new, a, b in made["marks"]]
        out.append(_table(["Point", "Points nearby before", "After",
                           f"Height change ({u})"], body))
        out.append(_note(f"Within {thin.NEAR / UNITS[u]:.2f} {u} of each surveyed point."))
    return "".join(out)


def _deliverables(project: Project) -> str:
    """The exported files, checked by reading them back."""
    found = deliverables.files(project)
    if not found:
        return ""
    u, d = project.crs.unit, project.crs.decimals
    out = [_heading("Deliverables", "deliverables")]
    if project.settings.get(ORTHO_STALE):
        out.append(_callout("The calibration or dense cloud changed after these files were made. "
                            "Run Orthomosaic again before handing them on."))
    body = []
    for f in found:
        made = f"{f.made:%b} {f.made.day}, {f.made.hour % 12 or 12}:{f.made:%M %p}"
        note = f"<b><font color='#a15c00'>{f.note}</font></b>" if f.note else "OK"
        body.append([escape(f.name), made, f.detail or "–", escape(f.system) or "–", note])
    out.append(_table(["File", "Made", "Size", "Coordinate system", "Status"], body))

    points = sorted(densereport.surveyed(project), key=lambda p: p.role != ROLE_CONTROL)
    read = deliverables.heights(project, points)
    if read:
        out.append(_subheading(f"Heights at surveyed points (file minus surveyed, {u})"))
        kind = lambda p: "Control" if p.role == ROLE_CONTROL else "Check"
        off = {name: [(p, z, None if z is None else z - p.z) for p, z in values]
               for name, values in read.items()}
        body = [[escape(p.name), kind(p),
                 *("–" if rows[i][2] is None else f"{rows[i][2]:+.{d}f}" for rows in off.values())]
                for i, p in enumerate(points)]
        for role, label in ((ROLE_CONTROL, "control"), (ROLE_CHECK, "check")):
            found_rms = [densereport.rms(rows, role) for rows in off.values()]
            if any(found_rms):
                body.append([f"<b>RMS error, {label}</b>", "",
                             *(f"<b>{x[1]:.{d}f}</b>" if x else "–" for x in found_rms)])
        out.append(_table(["Point", "Type", *off], body))
        out.append(_note("The ground model removes buildings, cars and plants, so compare it "
                         "only at points on the ground."))
    fit = deliverables.contour_fit(project)
    if fit:
        out.append(_note(f"Contour lines against the ground model: half their vertices are within "
                         f"{fit[0]:.{d}f} {u}, and 95% within {fit[1]:.{d}f} {u}. Lines are drawn "
                         "from a smoothed copy of the ground, so they won't match exactly."))

    pictures = deliverables.chips(project, points)
    if pictures:
        out.append(_subheading("Surveyed positions on the orthomosaic"))
        columns = 4
        rows = -(-len(pictures) // columns)
        fig = Figure(figsize=(8, 2.15 * rows), dpi=110)
        for i, (p, picture) in enumerate(pictures):
            ax = fig.add_subplot(rows, columns, i + 1)
            ax.imshow(picture, extent=(-1, 1, -1, 1))
            for xs, ys in (((-1, -0.15), (0, 0)), ((0.15, 1), (0, 0)),
                           ((0, 0), (-1, -0.15)), ((0, 0), (0.15, 1))):
                ax.plot(xs, ys, color="#ff2d8a", linewidth=0.8)
            ax.set_title(f"{p.name} ({kind_of(p)})", fontsize=8)
            ax.set_axis_off()
        fig.tight_layout()
        out.append(_figure(fig))
        out.append(_note(f"Each picture is {2 * deliverables.CHIP / UNITS[u]:.1f} {u} across. The "
                         "lines point at the surveyed position: the target or mark should sit "
                         "where they would cross. This is for you to judge by eye."))
    return "".join(out)


def kind_of(p) -> str:
    return "control" if p.role == ROLE_CONTROL else "check"


def _dense_settings(used: dict | None) -> str:
    if not used:
        return ""
    engine = dict(ENGINES)[used.get("engine", "colmap")]
    parts = [f"Engine {engine}"]
    if used.get("scale"):
        parts.append(f"Image Scale 1/{round(1 / used['scale'])}" if used["scale"] < 1
                     else "Image Scale Full")
    density = {key: title for key, title, _ in DENSITIES}.get(used.get("density"))
    if density:
        parts.append(f"Point Density {density.split(' (')[0]}")
    if "min_matches" in used:
        parts.append(f"Minimum Matches {used['min_matches']}")
    if "noise" in used:
        parts.append(f"Noise Filtering {used['noise'].title()}")
    if "window" in used and engine != "OpenMVS":
        parts.append(f"Matching Window Size {used['window']} × {used['window']}")
    if "cross_check" in used:
        parts.append(f"Cross-Check {'On' if used['cross_check'] else 'Off'}")
    return ", ".join(parts)


def _nice(value: float) -> float:
    magnitude = 10 ** np.floor(np.log10(max(value, 1e-9)))
    return float(min((k * magnitude for k in (1, 2, 2.5, 5, 10)), key=lambda x: abs(x - value)))


def _density(project: Project, dense) -> Figure:
    fig, ax = _axes(project)
    filled = dense.density[dense.density > 0]
    middle = float(np.median(filled)) if filled.size else 1.0
    edges = sorted({_nice(middle * k) for k in (0.25, 0.5, 1.0, 1.5)})
    colors = OVERLAP_COLORS[-(len(edges) + 1):]
    ax.imshow(np.ma.masked_equal(dense.density, 0), extent=dense.extent, origin="lower",
              cmap=ListedColormap(colors), norm=BoundaryNorm([0, *edges, 1e12], len(colors)),
              interpolation="nearest")
    ax.grid(False)
    _ground_points(ax, project)
    labels = [f"Under {edges[0]:g}", *(f"{a:g} to {b:g}" for a, b in zip(edges, edges[1:])),
              f"Over {edges[-1]:g}"]
    handles, names = ax.get_legend_handles_labels()
    handles += [Patch(color=c) for c in colors]
    ax.legend(handles, names + labels, loc="upper left", bbox_to_anchor=(0, 1.14), ncols=4,
              frameon=False, fontsize=8, labelcolor=INK, borderaxespad=0)
    return fig


def _heading(title: str, anchor: str = "") -> str:
    mark = f"<a name='{anchor}'></a>" if anchor else ""
    return f"<h2 align='center'>{mark}{report_art.band(title)}</h2>"


def _subheading(title: str) -> str:
    return f"<h3 align='center'>{report_art.subband(title)}</h3>"


def _block(cell: str, background: str = "") -> str:
    """Something kept to the width of the headings."""
    colour = f" bgcolor='{background}'" if background else ""
    return (f"<table align='center' width='{WIDTH}' cellpadding='7' cellspacing='0'>"
            f"<tr><td{colour}>{cell}</td></tr></table>")


def _note(text: str) -> str:
    return _block(f"<font color='{MUTED}'>{text}</font>")


def _callout(text: str) -> str:
    return _block(text, "#fff0cc")


class _Pill(str):
    """A result cell, coloured by how it went."""

    def __new__(cls, status: str):
        colour, background, words = STATUS[status]
        cell = super().__new__(cls, f"<b><font color='{colour}'>{words}</font></b>")
        cell.background = background
        return cell


def _table(head: list[str], rows: list[list[str]]) -> str:
    out = [f"<table align='center' width='{WIDTH}' cellpadding='6' cellspacing='0'>"]
    if any(head):
        out.append("<tr>" + "".join(f"<th bgcolor='{HEAD_BG}'>{h}</th>" for h in head) + "</tr>")
    for i, row in enumerate(rows):
        total = str(row[0]).startswith("<b>") and head[0] != "Check"
        shade = BOLD_BG if total else STRIPE if i % 2 else "#ffffff"
        out.append("<tr>" + "".join(
            f"<td bgcolor='{getattr(c, 'background', shade)}'>{c}</td>" for c in row) + "</tr>")
    return "".join(out) + "</table>"


def _tiles(project: Project) -> str:
    """The figures people look for first, large."""
    r, u, d = project.results, project.crs.unit, project.crs.decimals
    calibrated = sum(c.calibrated for c in r.cameras)
    tiles = [("Photos calibrated", f"{calibrated} / {len(r.cameras)}", "")]
    if r.gsd:
        tiles.append(("Ground sampling distance", f"{r.gsd:.3f}", u))
    for role, title in ((ROLE_CONTROL, "Control RMS error"), (ROLE_CHECK, "Check RMS error")):
        off = [math.dist(r.points[p.name].computed, (p.e, p.n, p.z))
               for p in project.points if p.role == role and p.name in r.points]
        if off:
            rms = math.sqrt(sum(v * v for v in off) / len(off))
            tiles.append((title, f"{rms:.{d}f}", u))
    cells = "".join(
        f"<td align='center' bgcolor='{BOLD_BG}' width='{WIDTH // len(tiles) - 8}'>"
        f"<span style='color: #2f6b43; font-size: 19pt; font-weight: 700;'>{value}</span>"
        f"<span style='color: {MUTED};'> {unit}</span><br>"
        f"<span style='color: {MUTED}; font-size: 8.5pt;'>{title}</span></td>"
        for title, value, unit in tiles)
    return (f"<table align='center' width='{WIDTH}' cellpadding='9' cellspacing='6'>"
            f"<tr>{cells}</tr></table>")


def _interval(a: float, b: float, d: int) -> str:
    if np.isinf(a):
        return f"Below {b:.{d}f}"
    if np.isinf(b):
        return f"Above {a:.{d}f}"
    return f"{a:.{d}f} to {b:.{d}f}"


def _points(project: Project, role: str) -> str:
    rows = report.point_rows(project, role)
    if not rows:
        return _note("None.")
    u, d = project.crs.unit, project.crs.decimals
    body = [[escape(x.name), *(f"{v:+.{d}f}" for v in x.error),
             "–" if x.reprojection_px is None else f"{x.reprojection_px:.2f}", str(x.images)]
            for x in rows]
    s = report.axis_stats([x.error for x in rows])
    for label, vals, sign in (("Mean", s.mean, "+"), ("Sigma", s.sigma, ""), ("RMS error", s.rms, "")):
        body.append([f"<b>{label}</b>", *(f"<b>{v:{sign}.{d}f}</b>" for v in vals), "", ""])
    return _table(["Point", f"Error E ({u})", f"Error N ({u})", f"Error Z ({u})",
                   "Reprojection (px)", "Images"], body)


def _figure(fig: Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=PAPER)
    data = base64.b64encode(buf.getvalue()).decode()
    w, h = fig.get_size_inches()
    return (f"<p align='center'><img src='data:image/png;base64,{data}' width='{WIDTH}' "
            f"height='{round(WIDTH * h / w)}'></p>")


def _axes(project: Project, height: float = 4.2):
    fig = Figure(figsize=(7.6, height), layout="constrained")
    ax = fig.add_subplot()
    ax.set_aspect("equal", adjustable="datalim")
    _style(ax)
    ax.set_xlabel(f"Easting ({project.crs.unit})", color=MUTED, fontsize=8)
    ax.set_ylabel(f"Northing ({project.crs.unit})", color=MUTED, fontsize=8)
    return fig, ax


def _style(ax) -> None:
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=7, length=0)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: f"{v:,.0f}")


def _legend(ax) -> None:
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.1), ncols=4, frameon=False,
              fontsize=8, labelcolor=INK, borderaxespad=0)


def _ground_points(ax, project: Project) -> None:
    for role, color, marker, label in ((ROLE_CONTROL, ORANGE, "^", "Control point"),
                                       (ROLE_CHECK, AQUA, "s", "Check point")):
        pts = [p for p in project.points if p.role == role]
        if pts:
            ax.plot([p.e for p in pts], [p.n for p in pts], marker, color=color, markersize=8,
                    markeredgecolor="white", markeredgewidth=1.2, label=label)


def _initial_positions(project: Project) -> Figure:
    fig, ax = _axes(project)
    xy = np.array([c.initial[:2] for c in project.results.cameras if c.initial]).reshape(-1, 2)
    # Photo order is flight order, so the line shows the flight path.
    ax.plot(xy[:, 0], xy[:, 1], color=AXIS, linewidth=1, label="Flight order")
    ax.plot(xy[:, 0], xy[:, 1], "o", color=BLUE, markersize=5.5, markeredgecolor="white",
            markeredgewidth=0.8, label="Initial position")
    _ground_points(ax, project)
    _legend(ax)
    return fig


def _exaggeration(project: Project) -> float:
    err = report.camera_errors(project)
    if len(err) == 0:
        return 1
    xy = np.array([c.computed[:2] for c in project.results.cameras if c.calibrated and c.computed])
    typical = np.sqrt((err[:, :2] ** 2).sum(1).mean()) or 1
    raw = max(1.0, 0.04 * np.ptp(xy, axis=0).max() / typical)
    magnitude = 10 ** np.floor(np.log10(raw))
    return max(k for k in (1, 2, 5) if k * magnitude <= raw) * magnitude


def _computed_positions(project: Project) -> Figure:
    fig, ax = _axes(project)
    k = _exaggeration(project)
    cams = [c for c in project.results.cameras if c.calibrated and c.computed]
    for c in cams:
        if c.initial:
            a, b = np.array(c.computed[:2]), np.array(c.initial[:2])
            ax.plot(*zip(a, a + (b - a) * k), color=MUTED, linewidth=1)
    ax.plot([c.computed[0] for c in cams], [c.computed[1] for c in cams], "o", color=BLUE,
            markersize=5.5, markeredgecolor="white", markeredgewidth=0.8, label="Computed position")
    _ground_points(ax, project)
    _legend(ax)
    return fig


def _preview(project: Project) -> str:
    products = project.products
    stale = bool(project.settings.get(ORTHO_STALE))
    items = []
    if full_is_current(project):
        items.append(("Orthomosaic", products.orthomosaic))
    elif preview_is_current(project):
        items.append(("Preview, low resolution", products.preview))
    elif products.orthomosaic:
        items.append(("Orthomosaic, not current" if stale else "Orthomosaic", products.orthomosaic))
    if products.dsm and not stale:
        items.append(("Surface model, from the dense point cloud", products.dsm))
    if products.sparse_dsm and not stale:
        items.append(("Sparse surface model, before densification", products.sparse_dsm))
    items = [(t, p) for t, p in items if Path(p).exists()]
    if not items:
        return _note("Not available.")
    fig = Figure(figsize=(7.6, 3.3), layout="constrained")
    for i, (title, path) in enumerate(items, 1):
        ax = fig.add_subplot(1, len(items), i)
        raster = Raster(path)
        ax.imshow(raster.read_rgba(1200)[0])
        ax.set_axis_off()
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        if raster.is_elevation:
            lo, hi = raster.elevation_range()
            ax.text(0, -0.03, f"Elevation {lo:,.1f} (dark) to {hi:,.1f} (light) {project.crs.unit}",
                    transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
    return _figure(fig)


def _overlap(project: Project) -> Figure:
    fig, ax = _axes(project)
    values, (w, s, e, n) = Raster(project.products.overlap).read_values(1200)
    shown = np.ma.masked_less(np.nan_to_num(values), 1)
    im = ax.imshow(shown, extent=(w, e, s, n), cmap=ListedColormap(OVERLAP_COLORS),
                   norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 1e9], 5), interpolation="nearest")
    ax.grid(False)
    bar = fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4, 5], spacing="uniform", shrink=0.6)
    bar.ax.set_yticks([1, 2, 3, 4, 5e8], ["1", "2", "3", "4", "5+"])
    bar.set_label("Overlapping images", color=MUTED, fontsize=8)
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
    bar.outline.set_visible(False)
    return fig
