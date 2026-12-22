"""Render the accuracy report as HTML.

Qt's rich-text engine lays this out on screen and in the PDF, so the markup
stays within the subset it supports (tables, no flexbox).
"""

from __future__ import annotations

import base64
import io
from datetime import date
from html import escape

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from . import report
from .project import ROLE_CHECK, ROLE_CONTROL, Project
from .raster import Raster

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# One hue, light to dark, for overlap counts 1, 2, 3, 4, 5+.
OVERLAP_COLORS = ["#d6efd9", "#aad9b1", "#73bb83", "#3f9457", "#1c5c33"]
STATUS = {report.PASS: ("#006c10", "✓ Pass"), report.WARN: ("#8a5a00", "! Review"),
          report.FAIL: ("#b32425", "✕ Fail"), report.NONE: (MUTED, "– Not rated")}

WIDTH = 660


def render(project: Project) -> str:
    r, crs = project.results, project.crs
    parts = [f"""<html><head><style>
body {{ font-family: 'Segoe UI', Arial; font-size: 10pt; color: {INK}; }}
h1 {{ font-size: 20pt; font-weight: 600; margin-bottom: 0; color: #235c38; }}
h2 {{ font-size: 13pt; font-weight: 600; color: #2f7d4a; margin-top: 26px; margin-bottom: 6px; }}
h3 {{ font-size: 10pt; font-weight: 600; margin-top: 14px; margin-bottom: 4px; }}
p.note {{ color: {MUTED}; }}
th {{ color: {MUTED}; font-weight: normal; text-align: left; }}
</style></head><body>"""]
    add = parts.append
    add(f"<h1>{escape(project.name)}</h1><p class='note'>Accuracy and precision report, "
        f"{date.today():%B %d, %Y}</p>")
    if r.simulated:
        add("<table width='100%' cellpadding='8' bgcolor='#fff0cc'><tr><td><b>Simulated data.</b> "
            "Generated to demonstrate the software. These are not survey results.</td></tr></table>")
    if not r.cameras:
        add("<p>There are no results to report yet. This report fills in after the photos "
            "are aligned.</p>")
        add(_table(["", ""], [["Photos imported", str(len(project.photos))],
                              ["Photos with GPS", str(sum(p.geolocated for p in project.photos))],
                              ["Ground points", str(len(project.points))],
                              ["Coordinate system", crs.name]]))
        add("</body></html>")
        return "".join(parts)

    u = crs.unit
    calibrated = [c for c in r.cameras if c.calibrated]
    add("<h2>Summary</h2>")
    epsg = f" (EPSG:{crs.epsg})" if crs.epsg else ""
    rows = [["Coordinate system", escape(crs.name) + epsg],
            ["Vertical datum", escape(crs.vertical)], ["Unit", u]]
    if r.gsd:
        rows.append(["Ground sampling distance", f"{r.gsd:.3f} {u}"])
    if r.area:
        rows.append(["Area covered", f"{r.area:,.0f} sq {u}"])
    if r.tie_points:
        rows.append(["Tie points", f"{r.tie_points:,}"])
    add(_table(["", ""], rows))

    add("<h2>Quality check</h2>")
    add(_table(["Check", "Result", "Detail"],
               [[c.title, f"<b><font color='{STATUS[c.status][0]}'>{STATUS[c.status][1]}</font></b>",
                 escape(c.detail)] for c in report.quality_checks(project)]))

    add("<h2>Preview</h2>")
    add(_preview(project))

    add("<h2>Image calibration details</h2>")
    located = sum(c.initial is not None for c in r.cameras)
    add(_table(["", "Images"], [
        ["Total", str(len(r.cameras))], ["Calibrated", str(len(calibrated))],
        ["Geolocated", str(located)],
        ["Not calibrated", ", ".join(escape(c.photo) for c in r.cameras if not c.calibrated) or "None"],
    ]))

    add("<h2>Initial image positions</h2>")
    add(_figure(_initial_positions(project)))
    add("<h2>Computed image positions</h2>")
    add(_figure(_computed_positions(project)))
    add(f"<p class='note'>Lines run from the initial to the computed position, "
        f"exaggerated {_exaggeration(project):,.0f} times.</p>")

    add("<h2>Absolute camera position and orientation uncertainties</h2>")
    unc = report.uncertainties(project)
    if unc:
        mean, sigma = unc
        head = ["", f"E ({u})", f"N ({u})", f"Z ({u})", "Omega (deg)", "Phi (deg)", "Kappa (deg)"]
        fmt = ["{:.4f}"] * 6
        add(_table(head, [["Mean", *(f.format(v) for f, v in zip(fmt, mean))],
                          ["Sigma", *(f.format(v) for f, v in zip(fmt, sigma))]]))
    else:
        add("<p>Not available.</p>")

    add("<h2>Camera overlap</h2>")
    add(_figure(_overlap(project)) if project.products.overlap else "<p>Not available.</p>")

    add("<h2>Geolocation</h2>")
    for role, title in ((ROLE_CONTROL, "Ground control points"), (ROLE_CHECK, "Check points")):
        add(f"<h3>{title}</h3>")
        add(_points(project, role))

    add("<h3>Geolocation variance</h3>")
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
        add("<p class='note'>Error is the initial position minus the computed position.</p>")
    else:
        add("<p>Not available.</p>")

    add("<h3>Relative geolocation variance</h3>")
    rel = report.relative_variance(project)
    if rel is not None:
        add(_table(["Error within", "E (% of images)", "N (% of images)", "Z (% of images)"],
                   [[f"{k} x stated accuracy", *(f"{v:.1f}" for v in row)]
                    for k, row in enumerate(rel, 1)]))
        add("<p class='note'>If stated accuracies are realistic, about 68%, 95% and 99.7% "
            "of images fall within 1, 2 and 3 times.</p>")
    else:
        add("<p>Not available. The photos have no stated position accuracy.</p>")
    add("</body></html>")
    return "".join(parts)


def _table(head: list[str], rows: list[list[str]]) -> str:
    line = f"border-bottom: 1px solid {GRID};"
    out = ["<table width='100%' cellpadding='5' cellspacing='0'>"]
    if any(head):
        out.append("<tr>" + "".join(f"<th style='{line}'>{h}</th>" for h in head) + "</tr>")
    for row in rows:
        out.append("<tr>" + "".join(f"<td style='{line}'>{c}</td>" for c in row) + "</tr>")
    return "".join(out) + "</table>"


def _interval(a: float, b: float, d: int) -> str:
    if np.isinf(a):
        return f"Below {b:.{d}f}"
    if np.isinf(b):
        return f"Above {a:.{d}f}"
    return f"{a:.{d}f} to {b:.{d}f}"


def _points(project: Project, role: str) -> str:
    rows = report.point_rows(project, role)
    if not rows:
        return "<p>None.</p>"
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
    fig.savefig(buf, format="png", dpi=200, facecolor="white")
    data = base64.b64encode(buf.getvalue()).decode()
    w, h = fig.get_size_inches()
    return f"<p><img src='data:image/png;base64,{data}' width='{WIDTH}' height='{round(WIDTH * h / w)}'></p>"


def _axes(project: Project, height: float = 4.6):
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
    items = [(t, p) for t, p in (("Orthomosaic", project.products.orthomosaic),
                                 ("Sparse surface model, before densification",
                                  project.products.sparse_dsm)) if p]
    if not items:
        return "<p>Not available.</p>"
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
