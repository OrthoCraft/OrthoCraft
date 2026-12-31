"""Calibration: align the photos, tie them to control, and report the fit.

run() does everything. optimize() repeats only the last part, on the saved
alignment, after marks or control points have changed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from ..core import adjust as ba, georef
from ..core import crs as crs_mod
from ..core.options import CalibrationOptions
from ..core import lenses as lenses_mod
from ..core import preflight
from ..core import detail
from ..core.log import duration
from ..core import photos as photos_mod
from ..core.changes import snapshot
from ..core.predict import Predictor
from . import itps, refine
from ..core.project import (ROLE_CONTROL, ROLE_OFF, UNITS, CameraResult, PointResult, Products,
                            Project, Results)

NEIGHBOURS = 24  # photos each photo is matched against on a grid flight
OBLIQUE_NEIGHBOURS = 40  # tilted photos overlap ones farther away
CORRIDOR_NEIGHBOURS = 16
FREE_NEIGHBOURS = 60
MAX_POINTS = 60_000  # tie points kept for the adjustment
_CELLS = (8, 6)  # parts of each photo that each want their own tie points


@dataclass
class ControlMiss:
    """One control point tested against the others, in project units."""

    name: str
    across: float | None  # None when it has too few marks to test
    height: float | None
    position_off: bool
    height_off: bool
    use: str = "both"


def work_folder(project_path: Path) -> Path:
    return project_path.with_name(project_path.stem + "_processing") / "align"


def has_alignment(folder: Path) -> bool:
    return (folder / "model.npz").exists()


def fingerprint(project: Project) -> str:
    """Changes whenever a mark or control point does."""
    data = [(p.name, p.role, p.e, p.n, p.z, p.acc_h, p.acc_v,
             sorted((Path(k).name, v) for k, v in p.marks.items()),
             *([p.use] if p.use != "both" else [])) for p in project.points]
    if project.crs.geoid:  # the photo heights change with it
        data.append(project.crs.geoid)
    return hashlib.sha1(json.dumps(data).encode()).hexdigest()


_REFINE = ("internal", "joint_control", "external", "relative_confidence", "auto_itps",
           "vertex_conversion", "export_cameras", "ortho_preview")


# Matching the photos -----------------------------------------------------

def run(project: Project, folder: Path, progress) -> tuple[Products, Results]:
    if project.crs.is_local:
        raise ValueError("Alignment needs a State Plane or UTM coordinate system for now.")
    photos = [p for p in project.photos if p.enabled]
    missing = [p for p in photos if not Path(p.path).exists()]
    if missing:
        raise ValueError(f"{len(missing)} photos can't be found. Use Relink Photos on the Photos page.")
    if len(photos) < 3:
        raise ValueError("At least 3 photos are needed.")
    if problem := preflight.method_problem(project):
        raise ValueError(problem)
    folder.mkdir(parents=True, exist_ok=True)

    try:
        root = Path(os.path.commonpath([str(Path(p.path).parent) for p in photos]))
    except ValueError as exc:
        raise ValueError("The photos need to be on the same drive.") from exc
    groups, lenses = lenses_mod.group(photos)
    images = [{"name": Path(p.path).relative_to(root).as_posix(), "group": g, "serial": p.serial}
              for p, g in zip(photos, groups)]

    started = time.monotonic()
    options = CalibrationOptions.of(project)
    longest = max(max(p.width, p.height) for p in photos)
    job = {"root": str(root), "images": images, "lenses": lenses,
           "pairs": _pairs(project, photos, [x["name"] for x in images], options),
           "feature_size": round(longest * options.image_scale), "upscale": options.image_scale > 1,
           "keypoints": options.max_keypoints, "verified": options.verified_matching,
           "method": options.pipeline, "options": asdict(options),
           "rematch": options.rematch}
    if not job["pairs"]:
        raise ValueError("The matching options pair no photos. Turn more of them on.")
    if options.pipeline == "alternative":
        job["positions"] = _positions(project, photos, job["images"])
    (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
    _engine(folder, lambda f, m: progress(0.93 * f, m))
    products, results = optimize(project, folder, lambda f, m: progress(0.93 + 0.07 * f, m))
    results.seconds = job["seconds"] = time.monotonic() - started
    (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
    return products, results


def _positions(project: Project, photos, images) -> dict[str, list[float]]:
    """Each photo's GPS position in metres near the site, to guide its placement."""
    found = {x["name"]: crs_mod.photo_position(p, project.crs) for p, x in zip(photos, images)}
    found = {name: at for name, at in found.items() if at is not None}
    centre = np.round(np.mean(list(found.values()), axis=0))
    unit = UNITS[project.crs.unit]
    return {name: ((np.array(at) - centre) * unit).tolist() for name, at in found.items()}


def rematch(project: Project, folder: Path, progress) -> tuple[Products, Results]:
    """Start from the calibrated cameras, look for more matches, then re-optimize."""
    missing = "The last calibration's matches are gone. Run Calibration again."
    if not (folder / "database.db").is_file() or not (folder / "job.json").is_file():
        raise ValueError(missing)
    started = time.monotonic()
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    root = Path(job["root"])
    names = {Path(x["name"]).name: x["name"] for x in job["images"]}
    wanted = set()
    for point in project.points:  # photos showing the same mark are worth comparing
        if point.role == ROLE_OFF:
            continue
        seen = sorted(names[Path(k).name] for k in point.marks if Path(k).name in names)
        for i, a in enumerate(seen):
            for b in seen[i + 1:i + 1 + NEIGHBOURS]:
                wanted.add((a, b))
    again = dict(job, mode="rematch", more_pairs=sorted(wanted))
    (folder / "rematch.json").write_text(json.dumps(again), encoding="utf-8")
    if not (root / job["images"][0]["name"]).is_file():
        raise ValueError("The photos can't be found. Use Relink Photos on the Photos page.")
    _engine(folder, lambda f, m: progress(0.85 * f, m), "rematch.json")
    products, results = optimize(project, folder, lambda f, m: progress(0.85 + 0.15 * f, m))
    results.seconds = job.get("seconds")  # still the time a full run takes
    project.settings["rematch_seconds"] = time.monotonic() - started
    return products, results


def _pairs(project: Project, photos, names, options: CalibrationOptions) -> list[tuple[str, str]]:
    """Which photos to compare with which."""
    at = [crs_mod.photo_position(p, project.crs) for p in photos]
    placed = [i for i, v in enumerate(at) if v is not None]
    xy = np.array([at[i][:2] for i in placed])
    taken = sorted(range(len(photos)), key=lambda i: (photos[i].timestamp, photos[i].path))
    pairs = set()

    def add(i, j):
        if i != j:
            pairs.add((min(i, j), max(i, j)))

    def nearest(count):
        if len(placed) < 2:
            return
        _, near = cKDTree(xy).query(xy, min(count + 1, len(placed)))
        for i, row in zip(placed, np.atleast_2d(near)):
            for j in row:
                add(i, placed[j])

    def in_sequence(count, order):
        for k, i in enumerate(order):
            for j in order[k + 1:k + 1 + count]:
                add(i, j)

    custom = options.template == "custom"
    if options.neighbours_mode == "custom":  # the user's own count, for any template
        nearest(options.neighbours)
        if not custom:
            in_sequence({"grid": 2, "oblique": 4, "corridor": 8, "free": 10}[options.template],
                        taken)
    elif options.template == "grid":
        nearest(NEIGHBOURS)
        in_sequence(2, taken)
    elif options.template == "oblique":
        nearest(OBLIQUE_NEIGHBOURS)
        in_sequence(4, taken)
    elif options.template == "corridor":
        nearest(CORRIDOR_NEIGHBOURS)
        in_sequence(8, taken)
    elif options.template == "free":
        nearest(FREE_NEIGHBOURS)
        in_sequence(10, taken)
    if custom and options.use_time:
        if options.time_across_cameras:
            in_sequence(options.time_neighbours, taken)
        else:
            for camera in {p.camera for p in photos}:
                in_sequence(options.time_neighbours, [i for i in taken if photos[i].camera == camera])
    if custom and options.use_triangulation and len(placed) >= 3:
        try:
            for a, b, c in Delaunay(xy).simplices:
                for i, j in ((a, b), (b, c), (a, c)):
                    add(placed[i], placed[j])
        except QhullError:  # all in a line
            nearest(2)
    if custom and options.use_distance and len(placed) >= 2:
        order = [i for i in taken if at[i] is not None]
        spacing = np.median([math.dist(at[i][:2], at[j][:2]) for i, j in zip(order, order[1:])])
        for a, b in cKDTree(xy).query_pairs(options.relative_distance * spacing):
            add(placed[a], placed[b])
    if custom and options.use_points:
        predictor = Predictor(project)
        for point in project.points:
            if point.role == ROLE_OFF:
                continue
            seen = [i for i, p in enumerate(photos) if p.path in point.marks]
            seen += [i for i, p in enumerate(photos)
                     if p.path not in point.marks and predictor.covers(p, point)]
            count = 0
            for k, i in enumerate(seen):
                for j in seen[k + 1:]:
                    if count < options.pairs_per_point and (min(i, j), max(i, j)) not in pairs:
                        add(i, j)
                        count += 1
    # A photo without a position can only be found by comparing it with everything.
    if not custom:
        for i, v in enumerate(at):
            if v is None:
                for j in range(len(at)):
                    add(i, j)
    return [(names[a], names[b]) for a, b in sorted(pairs)]


class _Reporter:
    """Copies what the matching program prints into the detailed log, and says
    every half minute of silence that it is still working."""

    QUIET = 30.0

    def __init__(self, folder: Path, process):
        self.process = process
        self.path = folder.parent / detail.NAME
        self.tail = detail.Tail(folder / "log.txt")
        self.step, self.since = "", time.monotonic()
        self.said = self.since
        self.spent = 0.0, self.since  # processor seconds, when read

    def pass_on(self, message: str) -> None:
        now = time.monotonic()
        step = re.sub(r"[\d,]+( of [\d,]+)?", "#", message)
        if step != self.step:
            self.step, self.since = step, now
        lines = self.tail.lines()
        if lines:
            detail.write(self.path, [detail.parse(x) for x in lines])
            self.said = now
        elif now - self.said >= self.QUIET:
            text = f"Still working: {message}. {duration(now - self.since)} in this step"
            taken = detail.cores_used(getattr(self.process, "_handle", 0))
            if taken:
                cores = (taken[0] - self.spent[0]) / max(now - self.spent[1], 1e-3)
                text += f", using {cores:.1f} processor cores and {taken[1]:.1f} GB"
                self.spent = taken[0], now
            detail.write(self.path, [("Info", text + ".")])
            self.said = now


def _engine(folder: Path, progress, job: str = "job.json") -> None:
    """Run the matching program, passing its progress on. Stops it if cancelled."""
    log = folder / "log.txt"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")]))
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    with open(log, "w", encoding="utf-8", errors="replace") as errors:
        process = subprocess.Popen(
            [str(python), "-u", "-m", "photogrammetry.pipeline.sfm", str(folder / job)],
            stdout=subprocess.PIPE, stderr=errors, text=True, encoding="utf-8", errors="replace",
            env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines = queue.Queue()
        reader = threading.Thread(target=lambda: [*map(lines.put, process.stdout), lines.put(None)],
                                  daemon=True)
        reader.start()
        latest = 0.0, "Starting"
        report = _Reporter(folder, process)
        try:
            while True:
                report.pass_on(latest[1])
                try:
                    line = lines.get(timeout=1)
                except queue.Empty:
                    progress(*latest)  # so Cancel is noticed during long silent steps
                    continue
                if line is None:
                    break
                if line.startswith("@@ "):
                    _, fraction, message = line.rstrip("\n").split(" ", 2)
                    latest = float(fraction), message
                    progress(*latest)
            process.wait()
            report.pass_on(latest[1])
        finally:
            if process.poll() is None:
                if os.name == "nt":  # also stop the GPU program it started
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                                   capture_output=True,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                process.kill()
                process.wait()
    if process.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-12:]
        raise RuntimeError("Alignment failed.\n\n" + "\n".join(tail))


# Tying it to the ground --------------------------------------------------

def optimize(project: Project, folder: Path, progress) -> tuple[Products, Results]:
    fit = _fit(project, folder, progress)
    job, block, cs = fit.job, fit.block, project.crs
    progress(0.96, "Measuring errors")
    products, results = _report(project, folder, block, fit.spread, fit.colour, fit.photos,
                                fit.origin, fit.marks, fit.points, fit.locate,
                                float(job["lenses"][0][0]), progress)
    # Matching settings are those of the run; refinement settings are today's.
    results.options = {**asdict(fit.options), **{k: v for k, v in job.get("options", {}).items()
                                                 if k not in _REFINE and k != "pipeline"}}
    results.intersections = fit.intersections
    results.geoid = cs.geoid or ""
    serials = {x["name"]: x.get("serial") for x in job["images"]}
    found = [serials.get(str(n)) for n in fit.names]
    if None not in found:  # aligned since lenses were told apart by serial number
        results.serials = [next(s for s, g in zip(found, fit.group) if g == k)
                           for k in range(len(block.lens))]
    results.seconds = job.get("seconds")
    return products, results


def _fit(project: Project, folder: Path, progress) -> SimpleNamespace:
    """Fit the aligned cameras to the marks and control: everything short of reporting it."""
    progress(0.0, "Reading the alignment")
    with np.load(folder / "model.npz") as data:
        model = {k: data[k] for k in data.files}
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    root, cs = Path(job["root"]), project.crs
    options = CalibrationOptions.of(project)
    unit = UNITS[cs.unit]
    photo_of = {Path(p.path).relative_to(root).as_posix(): p for p in project.photos
                if Path(p.path).is_relative_to(root)}
    absent = [n for n in model["names"] if str(n) not in photo_of]
    if absent:
        raise ValueError("The photos have changed since they were aligned. Run Calibration again.")
    photos = [photo_of[str(n)] for n in model["names"]]

    # Work in metres near the site.
    positions = [crs_mod.photo_position(p, cs) for p in photos]
    known = np.array([v is not None for v in positions])
    points = [p for p in project.points if p.role != ROLE_OFF]
    if known.any():
        origin = np.round(np.mean([v for v in positions if v is not None], axis=0))
    elif points:
        origin = np.round(np.mean([(p.e, p.n, p.z) for p in points], axis=0))
    else:
        raise ValueError("Add control points, or use photos with GPS positions.")
    tags = np.array([(np.subtract(v, origin) * unit) if v is not None else (np.nan,) * 3
                     for v in positions])
    surveyed = {p.name: (np.array([p.e, p.n, p.z]) - origin) * unit for p in points}

    R, C, X = model["R"], model["C"], model["X"]
    lens, group = model["lens"].astype(float), model["group"]
    index = {Path(p.path).name: i for i, p in enumerate(photos)}
    marks = {p.name: [(index[Path(k).name], v) for k, v in p.marks.items() if Path(k).name in index]
             for p in points}

    def locate(point_name, R, C, lens):
        seen = marks[point_name]
        if len(seen) < 2:
            return None
        cam = np.array([i for i, _ in seen])
        return ba.triangulate(R[cam], C[cam], lens[group[cam]], np.array([v for _, v in seen], float))

    # First placement: from GPS, then moved onto control.
    control = [p for p in points if p.role == ROLE_CONTROL]
    if known.sum() >= 3:
        scale, turn, move = _similarity(C[known], tags[known])
    else:
        found = [(locate(p.name, R, C, lens), surveyed[p.name]) for p in control if p.use == "both"]
        found = [(f[0], s) for f, s in found if f is not None]
        if len(found) < 3:
            raise ValueError("Without GPS, mark at least 3 control points, using both position "
                             "and height, on 2 photos each.")
        scale, turn, move = _similarity(np.array([f for f, _ in found]), np.array([s for _, s in found]))
    R, C, X = R @ turn.T, scale * C @ turn.T + move, scale * X @ turn.T + move

    found = [(hit[0], surveyed[p.name], (p.uses_position, p.uses_position, p.uses_height))
             for p in control if (hit := locate(p.name, R, C, lens))]
    shift, shift_sigma = np.zeros(3), None
    # The height datum from height above take-off, for when no control gives a height.
    takeoff = [p.alt - p.rel_alt for p in photos if p.alt is not None and p.rel_alt is not None]
    heights = [p.z for p in points if p.uses_height]
    datum = 0.0
    if takeoff and heights and not cs.geoid:  # with a geoid, the photo heights stand
        datum = float(np.median(takeoff)) - float(np.median(heights)) * unit
    if found:
        # Camera GPS alone can leave the block tilted, above all on a narrow flight. Turn it
        # onto the control first; the adjustment only creeps there from a tilted start.
        here, there = np.array([f for f, *_ in found]), np.array([s for _, s, _ in found])
        uses = np.array([u for *_, u in found])
        full = uses.all(axis=1)
        if _spread_out(there[full], C):
            scale, turn, move = _similarity(here[full], there[full])
            R, C, X = R @ turn.T, scale * C @ turn.T + move, scale * X @ turn.T + move
            here = scale * here @ turn.T + move
        count = uses.sum(axis=0)
        move = np.where(uses, there - here, 0.0).sum(axis=0) / np.maximum(count, 1)
        if not count[2]:
            move[2] = -datum
        C, X, shift = C + move, X + move, -move
        shift_sigma = np.array([20.0, 20.0, 60.0])
    elif datum:
        move = np.array([0.0, 0.0, -datum])
        C, X, shift = C + move, X + move, -move

    # Which tie points to use.
    obs_cam, obs_point, obs_xy = model["obs_cam"], model["obs_point"], model["obs_xy"].astype(float)
    size = np.array([[p.width, p.height] for p in photos])
    keep = _thin(obs_cam, obs_point, obs_xy / size[obs_cam], X, C)
    colour = model["colour"][keep]
    X = X[keep]
    renumber = np.full(len(model["X"]), -1)
    renumber[keep] = np.arange(len(keep))
    used = renumber[obs_point] >= 0
    obs_cam, obs_point, obs_xy = obs_cam[used], renumber[obs_point[used]], obs_xy[used]

    centres = np.array([size[group == g][0] / 2 for g in range(len(lens))])
    pixel = max(size.max() / job.get("feature_size", 3000), 1.0) * 0.8  # tie point accuracy
    obs_sigma = np.full(len(obs_cam), pixel)

    # Control points join the block with their surveyed position.
    held, held_xyz, held_sigma = [], [], []
    for p in control:
        hit = locate(p.name, R, C, lens)
        if hit is None and not marks[p.name]:
            continue
        number = len(X)
        use = np.array([p.uses_position, p.uses_position, p.uses_height])
        hit = None if use.all() else locate(p.name, R, C, lens)
        # A half that isn't used starts where the photos put it, not at the survey.
        X = np.vstack([X, surveyed[p.name] if hit is None else
                       np.where(use, surveyed[p.name], hit[0])])
        colour = np.vstack([colour, np.array([255, 0, 0], np.uint8)])
        for cam, xy in marks[p.name]:
            obs_cam = np.append(obs_cam, cam)
            obs_point = np.append(obs_point, number)
            obs_xy = np.vstack([obs_xy, xy])
            obs_sigma = np.append(obs_sigma, 1.0)
        held.append(number)
        held_xyz.append(surveyed[p.name])
        held_sigma.append(np.where(use, [max(p.acc_h * unit, 0.005)] * 2
                                   + [max(p.acc_v * unit, 0.005)], np.inf))  # inf: not held

    # How closely cameras must follow their GPS positions, after the common shift.
    accurate = options.pipeline == "accurate"  # trust the recorded positions and angles
    if accurate and (problem := preflight.method_problem(project)):
        raise ValueError(problem)
    external = "high" if accurate else options.external
    tag_sigma = _tag_sigma(photos, external)
    free, trust = np.ones(9, bool), 1.0
    if options.internal == "leading":  # focal length and main distortion only
        free = np.array([True, True, False, False, True, False, False, False, False])
    elif options.internal == "none":
        free = np.zeros(9, bool)
    elif options.internal == "prior":
        trust = 0.1
    block = ba.Block(R, C, group, lens, X, obs_cam, obs_point, obs_xy, obs_sigma, tags, tag_sigma,
                     shift, shift_sigma, np.array(held, int), np.array(held_xyz).reshape(-1, 3),
                     np.array(held_sigma).reshape(-1, 3), free, trust)
    first = [photos[int(np.flatnonzero(group == g)[0])] for g in range(len(lens))]
    block.known_focal = np.array([lenses_mod.known_focal(p) or np.nan for p in first])
    block.known_sigma = lenses_mod.KNOWN_FOCAL_SIGMA
    for g in np.flatnonzero(np.isfinite(block.known_focal)):
        block.lens[g, :2] = block.known_focal[g]
    if accurate:
        block.turns = np.array([_recorded_rotation(p, cs) for p in photos])
    if not options.joint_control and held:  # settle the lens before control joins in
        block = _without_control(block, centres, lambda f: progress(0.02 + 0.08 * f, "Optimizing lens"))
    if options.vertex_conversion:
        colour = _tie_marked_points(project, block, colour, index)
    block, _ = ba.adjust(block, centres, lambda f: progress(0.1 + 0.4 * f, "Optimizing"))
    _sharpen(folder, photos, block, lambda f, m: progress(0.5 + 0.04 * f, m))
    intersections = 0
    if options.auto_itps:
        found = itps.detect([p.path for p in photos], block, folder / "intersections.npz",
                            _key(folder, photos), lambda f, m: progress(0.5, m))
        progress(0.52, "Matching intersections")
        ties, tracks = itps.match(block, found, pixel)
        colour = _add_ties(block, colour, ties, tracks, pixel, [255, 196, 0])
        intersections = len(tracks)

    # Drop bad tie points and settle again.
    error = _errors(block)
    bad = (error > 4 * pixel) & ~np.isin(block.obs_point, block.held_point)
    count = np.bincount(block.obs_point[~bad], minlength=len(block.X))
    good = ~bad & (count[block.obs_point] >= 2)
    alive = np.zeros(len(block.X), bool)
    alive[block.obs_point[good]] = True
    alive[block.held_point] = True
    number = np.cumsum(alive) - 1
    block.X, colour = block.X[alive], colour[alive]
    block.obs_cam, block.obs_xy = block.obs_cam[good], block.obs_xy[good]
    block.obs_sigma, block.obs_point = block.obs_sigma[good], number[block.obs_point[good]]
    block.held_point = number[block.held_point]
    block, spread = ba.adjust(block, centres, lambda f: progress(0.55 + 0.4 * f, "Refining"))

    return SimpleNamespace(job=job, options=options, names=model["names"], group=group,
                           block=block, spread=spread, centres=centres, colour=colour,
                           photos=photos, origin=origin, marks=marks, points=points,
                           locate=locate, intersections=intersections)


# Testing the control -------------------------------------------------------

LEAST_CONTROL = 4  # leaving one out must still leave three


def control_test(project: Project, folder: Path, progress) -> list[ControlMiss]:
    """Leave each control point out in turn and see where the others put it.

    A point that lands far from its survey value is the odd one out. It pulls its
    neighbours' misses up with it, so it is set aside and the rest are tested again.
    """
    control = [p for p in project.points if p.role == ROLE_CONTROL]
    enough = [p for p in control if len(p.marks) >= 2]
    halves = (sum(p.uses_position for p in enough), sum(p.uses_height for p in enough))
    if max(halves) < LEAST_CONTROL:
        raise ValueError(f"Test Control needs at least {LEAST_CONTROL} control points, "
                         "each marked on 2 photos.")
    fit = _fit(project, folder, lambda f, m: progress(0.3 * f, m))
    unit = UNITS[project.crs.unit]
    number = {}  # which block point each control point became
    for p in enough:
        at = (np.array([p.e, p.n, p.z]) - fit.origin) * unit
        number[p.name] = int(fit.block.held_point[np.linalg.norm(fit.block.held_xyz - at, axis=1).argmin()])
    gsd = _gsd(fit.block) / unit
    found, aside = {}, []
    for turn in range(3):
        trying = [n for n in number if n not in aside]
        for i, name in enumerate(trying):
            progress(0.3 + 0.7 * (turn + i / len(trying)) / (turn + 1),
                     f"Leaving out {name} ({i + 1} of {len(trying)})")
            out = [number[n] for n in (*aside, name)]
            off = _left_out(fit, number[name], out) / unit
            point = next(p for p in enough if p.name == name)
            # Too few points for a half, or a half this point doesn't use: not tested.
            if not (point.uses_position and halves[0] >= LEAST_CONTROL):
                off[:2] = np.nan
            if not (point.uses_height and halves[1] >= LEAST_CONTROL):
                off[2] = np.nan
            found[name] = off
        worst = judge({n: found[n] for n in trying}, gsd)
        if not worst or len(trying) <= LEAST_CONTROL:
            break
        aside.append(worst[0])
    limits = limits_for({n: m for n, m in found.items() if n not in aside}, gsd)
    rows = []
    for p in control:
        if p.name not in found:
            rows.append(ControlMiss(p.name, None, None, False, False))
            continue
        across, height = float(np.hypot(*found[p.name][:2])), float(found[p.name][2])
        rows.append(ControlMiss(p.name, None if np.isnan(across) else across,
                                None if np.isnan(height) else height, across > limits[0],
                                abs(height) > limits[1], p.use))
    return rows


def limits_for(misses: dict, gsd: float) -> tuple[float, float]:
    """How far across and in height a left-out point may land before it is doubted."""
    values = np.abs(np.array(list(misses.values())))
    across, height = np.hypot(values[:, 0], values[:, 1]), values[:, 2]
    median = lambda v: float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else 0.0
    return (max(3.5 * median(across), 5 * gsd), max(3.5 * median(height), 9 * gsd))


def judge(misses: dict, gsd: float) -> list[str]:
    """Names over the limits, the worst first."""
    limits = limits_for(misses, gsd)
    over = {n: float(np.fmax(np.hypot(*m[:2]) / limits[0], abs(m[2]) / limits[1]))
            for n, m in misses.items()}
    return sorted((n for n, v in over.items() if v > 1), key=lambda n: -over[n])


def _left_out(fit, point: int, out: list[int]) -> np.ndarray:
    """Where the block puts `point` without the survey values of `out`, less its own (metres)."""
    block = ba.Block(**vars(fit.block))
    keep = ~np.isin(block.held_point, out)
    block.held_point = block.held_point[keep]
    block.held_xyz, block.held_sigma = block.held_xyz[keep], block.held_sigma[keep]
    block, _ = ba.adjust(block, fit.centres, iterations=30)
    cam = block.obs_cam[block.obs_point == point]
    xy = block.obs_xy[block.obs_point == point]
    seen = ba.triangulate(block.R[cam], block.C[cam], block.lens[block.group[cam]], xy)
    at = seen[0] if seen else block.X[point]
    return at - fit.block.held_xyz[list(fit.block.held_point).index(point)]


def _gsd(block: ba.Block) -> float:
    """Ground size of a pixel, metres."""
    tie = ~np.isin(block.obs_point, block.held_point)
    ground = block.X[np.unique(block.obs_point[tie])]
    height = float(np.median(block.C[:, 2]) - np.median(ground[:, 2]))
    return height / float(block.lens[0, :2].mean())


def _tag_sigma(photos, external: str) -> np.ndarray:
    """How closely each camera is held to its GPS position: (photos, 3) metres."""
    floor_h, floor_v = {"low": (2.0, 3.0), "high": (0.02, 0.03)}.get(external, (0.5, 0.75))
    # A photo without an RTK fix claims centimetres it doesn't have: never trust it closely.
    loose = {p.path for p in photos_mod.unfixed(photos)}
    floors = [(max(floor_h, 0.5), max(floor_v, 0.75)) if p.path in loose else (floor_h, floor_v)
              for p in photos]
    return np.array([[max(p.acc_h or 2.0, h)] * 2 + [max(p.acc_v or 4.0, v)]
                     for p, (h, v) in zip(photos, floors)])


def _report(project, folder, block, spread, colour, photos, origin, marks, points, locate,
            initial_focal, progress):
    cs = project.crs
    unit = UNITS[cs.unit]
    error = _errors(block)
    tie = ~np.isin(block.obs_point, block.held_point)
    shift = block.shift / unit

    results = Results()
    by_path = {p.path: i for i, p in enumerate(photos)}
    for p in project.photos:
        if not p.enabled:
            continue
        position = crs_mod.photo_position(p, cs)
        initial = None
        if position is not None:  # without the height datum difference
            initial = [position[0], position[1], position[2] - shift[2]]
        i = by_path.get(p.path)
        if i is None:
            results.cameras.append(CameraResult(Path(p.path).name, False, initial, None, None, None,
                                                None, _in(p.acc_h, unit), _in(p.acc_v, unit)))
            continue
        results.cameras.append(CameraResult(
            Path(p.path).name, True, initial, (block.C[i] / unit + origin).tolist(),
            _angles(block.R[i]), (spread[i, 3:] / unit).tolist(), np.degrees(spread[i, :3]).tolist(),
            _in(p.acc_h, unit), _in(p.acc_v, unit), block.R[i].ravel().tolist(), int(block.group[i])))

    for p in points:
        hit = locate(p.name, block.R, block.C, block.lens)
        if hit is None:
            continue
        xyz, miss = hit
        names = [Path(photos[i].path).name for i, _ in marks[p.name]]
        results.points[p.name] = PointResult(
            (xyz / unit + origin).tolist(), len(names), float(np.mean(miss)),
            {n: float(m) for n, m in zip(names, miss)})

    tie_points = len(np.unique(block.obs_point[tie]))
    results.reprojection_px = float(error[tie].mean())
    results.tie_points = tie_points
    ground = block.X[np.unique(block.obs_point[tie])]
    height = float(np.median(block.C[:, 2]) - np.median(ground[:, 2]))
    focal = float(block.lens[0, :2].mean())
    results.gsd = height / focal / unit
    results.focal_initial_px = initial_focal
    results.focal_optimized_px = focal
    low, high = np.percentile(ground[:, :2], [1, 99], axis=0)
    results.area = float(np.prod(high - low)) / unit**2
    results.shift = shift.tolist() if block.shift_sigma is not None else None
    results.model = {"origin": origin.tolist(), "lenses": block.lens.tolist()}
    results.inputs, results.used = fingerprint(project), snapshot(project)
    results.made = datetime.now().isoformat(timespec="minutes")

    products = Products(**vars(project.products))
    cloud = folder / "sparse_cloud.las"
    _write_cloud(cloud, ground / unit + origin, colour[np.unique(block.obs_point[tie])],
                 georef.wkt(project.crs))
    products.point_cloud = str(cloud)
    products.confidence_cloud = ""
    if CalibrationOptions.of(project).relative_confidence:
        shaded = folder / "confidence_cloud.las"
        _write_cloud(shaded, ground / unit + origin, _confidence_colours(block, np.unique(block.obs_point[tie])),
                     georef.wkt(project.crs))
        products.confidence_cloud = str(shaded)
    if CalibrationOptions.of(project).export_cameras:
        _write_cameras(folder, project, results, block.lens)
    _sparse_cloud(replace(project, results=results, products=products), folder, progress)
    if CalibrationOptions.of(project).ortho_preview:
        _report_preview(replace(project, results=results, products=products), folder, progress)
    return products, results


def _sparse_cloud(project: Project, folder: Path, progress) -> None:
    """The sparse point cloud follows every calibration. A failure here must not lose it."""
    from . import sparse  # sparse imports from this package

    try:
        made, _ = sparse.run(project, folder,
                             lambda f, m: progress(0.965, "Making the sparse point cloud"))
        project.products.sparse = made.sparse
    except (OSError, ValueError, MemoryError) as exc:
        print(f"No sparse point cloud: {exc}", file=sys.stderr)


def _report_preview(project: Project, folder: Path, progress) -> None:
    """The quality report's quick orthomosaic. A failure here must not lose the calibration."""
    from . import ortho  # ortho imports from this package

    try:
        project.products.preview = ortho.preview(
            project, folder, lambda f, m: progress(0.97, "Making the report preview"))
    except (OSError, ValueError, MemoryError) as exc:
        print(f"No report preview: {exc}", file=sys.stderr)


def _recorded_rotation(photo, cs) -> np.ndarray:
    """The camera's rotation from its gimbal angles, or nan if the photo has none."""
    angles = (photo.yaw, photo.pitch, photo.roll)
    if any(a is None for a in angles) or photo.lat is None:
        return np.full((3, 3), np.nan)
    # Gimbal yaw is from true north; the grid's north is turned slightly from it.
    here = crs_mod.photo_position(photo, cs)
    north = crs_mod.photo_position(replace(photo, lat=photo.lat + 0.001), cs)
    yaw = math.radians(angles[0]) + math.atan2(north[0] - here[0], north[1] - here[1])
    pitch, roll = math.radians(angles[1]), math.radians(angles[2])
    forward = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch),
                        math.sin(pitch)])
    right = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    down = np.cross(forward, right)
    return np.array([math.cos(roll) * right + math.sin(roll) * down,
                     math.cos(roll) * down - math.sin(roll) * right, forward])


def _without_control(block: ba.Block, centres, progress) -> ba.Block:
    """Adjust on tie points and GPS alone, then hold the lens that gives."""
    tie = ~np.isin(block.obs_point, block.held_point)
    alone = ba.Block(**vars(block))
    alone.obs_cam, alone.obs_point = block.obs_cam[tie], block.obs_point[tie]
    alone.obs_xy, alone.obs_sigma = block.obs_xy[tie], block.obs_sigma[tie]
    alone.held_point = np.zeros(0, int)
    alone.held_xyz = alone.held_sigma = np.zeros((0, 3))
    alone, _ = ba.adjust(alone, centres, progress)
    block = ba.Block(**vars(block))
    block.R, block.C, block.lens, block.shift = alone.R, alone.C, alone.lens, alone.shift
    block.X = alone.X.copy()
    block.lens_free = np.zeros(9, bool)
    # Without control nothing pins the block down, so move it back onto control.
    offsets = []
    used = np.isfinite(block.held_sigma)
    for point, surveyed, use in zip(block.held_point, block.held_xyz, used):
        seen = block.obs_point == point
        cam = block.obs_cam[seen]
        hit = ba.triangulate(block.R[cam], block.C[cam], block.lens[block.group[cam]],
                             block.obs_xy[seen])
        if hit:
            offsets.append(np.where(use, surveyed - hit[0], np.nan))
    if offsets:
        offsets = np.array(offsets)
        count = np.isfinite(offsets).sum(axis=0)
        move = np.nansum(offsets, axis=0) / np.maximum(count, 1)
        block.C, block.X, block.shift = block.C + move, block.X + move, block.shift - move
    block.X[block.held_point] = np.where(used, block.held_xyz, block.X[block.held_point])
    return block


def _sharpen(folder: Path, photos, block: ba.Block, progress) -> None:
    """Refine the tie observations, remembering them for the next Re-optimize."""
    tie = ~np.isin(block.obs_point, block.held_point)
    before = block.obs_xy[tie]
    key = hashlib.sha1(_key(folder, photos).encode() + before.tobytes()).hexdigest()
    cache = folder / "sharpened.npz"
    saved = None
    if cache.exists():
        with np.load(cache) as data:
            if str(data["key"]) == key:
                saved = data["xy"], data["done"]
    if saved is None:
        xy, done = refine.sharpen([p.path for p in photos], block, progress)
        saved = xy[tie], done[tie]
        np.savez_compressed(cache, key=key, xy=saved[0], done=saved[1])
    at = np.flatnonzero(tie)
    block.obs_xy[at] = saved[0]
    block.obs_sigma[at[saved[1]]] = refine.SIGMA


def _key(folder: Path, photos) -> str:
    """Changes when the photos or the alignment they were found with do."""
    stamp = (folder / "model.npz").stat().st_mtime_ns
    return hashlib.sha1(json.dumps([stamp, [p.path for p in photos]]).encode()).hexdigest()


def _add_ties(block: ba.Block, colour, ties, tracks, sigma, shade):
    """Append tie points and their observations to the block."""
    if not len(tracks):
        return colour
    first = len(block.X)
    block.X = np.vstack([block.X, ties])
    cams = [c for track in tracks for c, _, _ in track]
    numbers = [first + i for i, track in enumerate(tracks) for _ in track]
    pixels = [(x, y) for track in tracks for _, x, y in track]
    block.obs_cam = np.append(block.obs_cam, cams)
    block.obs_point = np.append(block.obs_point, numbers)
    block.obs_xy = np.vstack([block.obs_xy, pixels])
    block.obs_sigma = np.append(block.obs_sigma, np.full(len(cams), sigma))
    return np.vstack([colour, np.tile(np.array(shade, np.uint8), (len(tracks), 1))])


def _tie_marked_points(project: Project, block: ba.Block, colour, index):
    """Points set to Off still tie their photos together; coordinates are ignored."""
    ties, tracks = [], []
    for point in project.points:
        seen = [(index[Path(k).name], v) for k, v in point.marks.items() if Path(k).name in index]
        if point.role != ROLE_OFF or len(seen) < 2:
            continue
        cam = np.array([i for i, _ in seen])
        hit = ba.triangulate(block.R[cam], block.C[cam], block.lens[block.group[cam]],
                             np.array([v for _, v in seen], float))
        if hit:
            ties.append(hit[0])
            tracks.append([(i, float(v[0]), float(v[1])) for i, v in seen])
    return _add_ties(block, colour, np.array(ties), tracks, 1.0, [0, 120, 255])


def _confidence_colours(block: ba.Block, points) -> np.ndarray:
    """Green where a tie point is well fixed, through yellow to red where it is weak."""
    d_point = ba._jacobians(block)[3] / block.obs_sigma[:, None, None]
    normal = np.zeros((len(block.X), 3, 3))
    np.add.at(normal, block.obs_point, d_point.transpose(0, 2, 1) @ d_point)
    spread = np.sqrt(np.abs(np.trace(np.linalg.pinv(normal[points]), axis1=1, axis2=2)))
    value = np.log(spread + 1e-9)
    low, high = np.percentile(value, [5, 95])
    weak = np.clip((value - low) / max(high - low, 1e-9), 0, 1)
    red = np.clip(2 * weak, 0, 1) * 230
    green = np.clip(2 - 2 * weak, 0, 1) * 190
    return np.column_stack([red, green, np.full(len(weak), 40)]).astype(np.uint8)


def _write_cameras(folder: Path, project: Project, results: Results, lens) -> None:
    unit = project.crs.unit
    rows = [f"# image, easting, northing, elevation ({unit}), omega, phi, kappa (degrees)"]
    rows += [f"{c.photo},{c.computed[0]:.4f},{c.computed[1]:.4f},{c.computed[2]:.4f},"
             f"{c.opk[0]:.6f},{c.opk[1]:.6f},{c.opk[2]:.6f}" for c in results.cameras if c.calibrated]
    (folder / "camera_externals.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rows = ["# lens, fx, fy, cx, cy (pixels), k1, k2, p1, p2, k3"]
    rows += [f"{i}," + ",".join(f"{v:.8g}" for v in values) for i, values in enumerate(lens)]
    (folder / "camera_internals.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _in(metres, unit):
    return None if metres is None else metres / unit


def _angles(R) -> list[float]:
    """Omega, phi, kappa in degrees."""
    M = np.diag([1.0, -1.0, -1.0]) @ R
    return [math.degrees(math.atan2(-M[2, 1], M[2, 2])),
            math.degrees(math.asin(float(np.clip(M[2, 0], -1, 1)))),
            math.degrees(math.atan2(-M[1, 0], M[0, 0]))]


def _errors(block: ba.Block) -> np.ndarray:
    uv, _ = ba.see(block.R[block.obs_cam], block.C[block.obs_cam],
                   block.lens[block.group[block.obs_cam]], block.X[block.obs_point])
    return np.linalg.norm(uv - block.obs_xy, axis=1)


def _spread_out(control: np.ndarray, cameras: np.ndarray) -> bool:
    """Whether the control covers enough ground, in two directions, to set the block's tilt."""
    if len(control) < 3:
        return False
    across = np.linalg.svd(control[:, :2] - control[:, :2].mean(0), compute_uv=False)
    flight = np.linalg.svd(cameras[:, :2] - cameras[:, :2].mean(0), compute_uv=False)
    reach = np.ptp(control[:, :2], axis=0).max() / max(np.ptp(cameras[:, :2], axis=0).max(), 1e-9)
    return bool(reach > 0.25 and across[1] > 0.1 * across[0] and flight[0] > 0)


def _similarity(source: np.ndarray, target: np.ndarray):
    """Scale, rotation and move that best carry source onto target."""
    keep = np.ones(len(source), bool)
    for _ in range(3):
        a, b = source[keep], target[keep]
        ma, mb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        turn = U @ D @ Vt
        scale = float((S * np.diag(D)).sum() / ((a - ma) ** 2).sum())
        move = mb - scale * turn @ ma
        miss = np.linalg.norm(scale * source @ turn.T + move - target, axis=1)
        keep = miss <= max(3 * np.median(miss), 1.0)
    return scale, turn, move


def _thin(obs_cam, obs_point, at, X, C) -> np.ndarray:
    """Which tie points to adjust with: every part of every photo covered, best points first.

    at: each observation's place in its photo, 0 to 1 both ways. A point is better for
    being seen by more photos from more widely separated directions. Reprojection error
    is left out on purpose: preferring small errors would favour points that agree with
    the lens as it is now, and hide where it is wrong."""
    points, cameras = len(X), len(C)
    if points <= MAX_POINTS:
        return np.arange(points)
    length = np.bincount(obs_point, minlength=points)
    ray = C[obs_cam] - X[obs_point]
    ray /= np.maximum(np.linalg.norm(ray, axis=1), 1e-9)[:, None]
    mean = np.column_stack([np.bincount(obs_point, ray[:, i], points) for i in range(3)])
    together = np.linalg.norm(mean, axis=1) / np.maximum(length, 1)
    angle = 2 * np.arccos(np.clip(together, -1, 1))  # how far apart the rays are
    score = np.sqrt(length) * np.minimum(angle, 0.5)

    across, down = (np.clip((at[:, i] * n).astype(int), 0, n - 1) for i, n in enumerate(_CELLS))
    cell = (obs_cam * _CELLS[1] + down) * _CELLS[0] + across
    order = np.argsort(obs_point, kind="stable")
    start = np.concatenate([[0], np.cumsum(length)]).tolist()
    cells = cell[order].tolist()
    full = 2.5 * MAX_POINTS * length.mean() / cameras / (_CELLS[0] * _CELLS[1])
    have = [0] * (cameras * _CELLS[0] * _CELLS[1])
    # Shuffle first so equal scores are picked evenly over the site.
    shuffled = np.random.default_rng(0).permutation(points)
    best = shuffled[np.argsort(-score[shuffled], kind="stable")].tolist()
    taken = np.zeros(points, bool)
    count = 0
    for share in (0.25, 0.5, 1.0):  # thin everywhere before thick anywhere
        quota = max(share * full, 1)
        for j in best:
            if count == MAX_POINTS:
                break
            mine = cells[start[j]:start[j + 1]]
            if not taken[j] and any(have[c] < quota for c in mine):
                taken[j] = True
                count += 1
                for c in mine:
                    have[c] += 1
    return np.flatnonzero(taken)


def _write_cloud(path: Path, xyz: np.ndarray, colour: np.ndarray, wkt: str = "") -> None:
    import laspy

    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets, header.scales = np.floor(xyz.min(0)), [0.001] * 3
    georef.stamp(header, wkt)
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz.T
    las.red, las.green, las.blue = (colour[:, i].astype(np.uint16) * 257 for i in range(3))
    las.write(path)
