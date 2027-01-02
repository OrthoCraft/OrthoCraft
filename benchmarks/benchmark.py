"""How repeatable, and how accurate, calibration and the dense cloud are on a real site.

    python benchmarks/benchmark.py SITE prepare SOURCE.octo     freeze a copy's points and marks
    python benchmarks/benchmark.py SITE baseline                three full runs
    python benchmarks/benchmark.py SITE colmap | medium         one run with that one thing different
    python benchmarks/benchmark.py SITE now NAME                one run of today's code
    python benchmarks/benchmark.py SITE report

Calibration runs on full size photos and the dense cloud at half size.
Everything is kept in compare/benchmark/SITE, never in the project it came from. A run that is
already there is not made again. Limits come from three runs only, so they are provisional.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "compare" / "benchmark"
HOME = ROOT  # the site's own folder, set in main
BASELINE = ("baseline-1", "baseline-2", "baseline-3")
# Points where the cloud is not the ground, shown but not judged. A tripod stood over
# Fairmont's 106 while flying.
COVERED_AT = {"fairmont": {"106"}}
COVERED: set[str] = set()
PRODUCTS = 3.0  # an accurate result is within this many ground sample distances of the survey
SLOWER = 1.25  # times the baseline before the time is mentioned
AXES = ("e", "n", "z", "cloud")


# Judging, kept apart from the running so it can be tested ----------------

def limits(runs: list[dict], survey: float) -> dict:
    """Per point and axis: the middle of the baseline runs, and how far from it is still the same.

    That is the whole spread of the runs, but never less than half the survey accuracy, so
    three runs that happen to agree don't fail a harmless change."""
    out = {}
    for name in runs[0]["errors"]:
        out[name] = {}
        for axis in AXES:
            values = [r["errors"][name][axis] for r in runs]
            if None not in values:
                out[name][axis] = (float(np.median(values)),
                                   max(float(np.ptp(values)), survey / 2))
    return out


def changes(run: dict, allowed: dict) -> dict[str, list[str]]:
    """What is not the same as the baseline, coordinates and dense heights apart."""
    out = {"coordinates": [], "dense heights": []}
    for name, axes in allowed.items():
        for axis, (middle, limit) in axes.items():
            if axis == "cloud" and name in COVERED:
                continue
            now = run["errors"].get(name, {}).get(axis)
            kind = "dense heights" if axis == "cloud" else "coordinates"
            if now is None:
                out[kind].append(f"{name} {axis}: missing")
            elif abs(now - middle) > limit:
                out[kind].append(f"{name} {axis}: {now:+.3f}, was {middle:+.3f} +/- {limit:.3f}")
    return out


def accuracy(run: dict) -> dict[str, tuple[float, float, bool]]:
    """(RMSE, required, met) against the survey at the check points. The requirement is fixed by
    the ground sample distance: how much runs vary has no say in it."""
    need = PRODUCTS * run["gsd"]
    checks = [n for n, role in run["roles"].items() if role == "check" and n in run["errors"]]
    rms = lambda axes, names: float(np.sqrt(sum(np.mean(
        [run["errors"][n][a] ** 2 for n in names]) for a in axes)))
    seen = [n for n in checks if n not in COVERED and run["errors"][n]["cloud"] is not None]
    out = {"horizontal": rms("en", checks), "vertical": rms("z", checks)}
    if seen:
        out["dense heights"] = rms(["cloud"], seen)
    return {k: (v, need, v <= need) for k, v in out.items()}


def _frozen() -> Path:
    return HOME / "frozen.pgproj"


# Running -----------------------------------------------------------------

def prepare(source: str) -> None:
    from photogrammetry.core.options import CalibrationOptions, DenseOptions
    from photogrammetry.core.project import Products, Project, Results

    if "Photogram Projects" in str(Path(source).resolve()):
        raise SystemExit("That is a real project. Give a copy.")
    HOME.mkdir(parents=True, exist_ok=True)
    if _frozen().exists():
        raise SystemExit(f"{_frozen()} is already there.")
    project = Project.load(source)
    project.results, project.products = Results(), Products()
    # Defaults are written out too, so a later change of one isn't taken for a change of result.
    calibration, cloud = CalibrationOptions(), DenseOptions()
    calibration.image_scale, cloud.scale = 1.0, 0.5
    calibration.store(project)
    cloud.store(project)
    project.save(_frozen())
    print(f"Frozen: {len(project.photos)} photos, {len(project.points)} points")


def _stamp() -> str:
    return hashlib.sha1(_frozen().read_bytes()).hexdigest()[:12]


def run(name: str, change=lambda project: None, reuse: str = "") -> dict:
    """reuse: start from this run's photo matching instead of matching again."""
    from photogrammetry.core import densereport
    from photogrammetry.core.project import Project
    from photogrammetry.pipeline import align, dense

    record = HOME / f"{name}.json"
    if record.exists():
        found = json.loads(record.read_text())
        if found["frozen"] != _stamp():
            raise SystemExit(f"{name} was made from other points or settings.")
        return found
    place = HOME / name
    shutil.rmtree(place, ignore_errors=True)  # what an interrupted run left
    place.mkdir()
    path = place / "site.pgproj"
    shutil.copy2(_frozen(), path)
    project = Project.load(path)
    change(project)
    folder = align.work_folder(path)
    last = [""]

    def said(fraction, message):
        if message != last[0]:
            last[0] = message
            print(f"{name}: {fraction:4.0%} {message}", flush=True)

    began = time.monotonic()
    if reuse:
        folder.mkdir(parents=True)
        for file in ("model.npz", "job.json"):
            shutil.copy2(align.work_folder(HOME / reuse / "site.pgproj") / file, folder / file)
        project.products, project.results = align.optimize(project, folder, said)
    else:
        project.products, project.results = align.run(project, folder, said)
    calibrated = time.monotonic()
    project.products, project.results = dense.run(project, folder, said)
    done = time.monotonic()
    project.settings["dense_used"] = project.settings["dense"]
    project.save(path)
    heights = densereport.read(project).heights
    r = project.results
    found = {"name": name, "frozen": _stamp(), "unit": project.crs.unit, "gsd": r.gsd,
             "roles": {p.name: p.role for p in project.points},
             "survey": min(min(p.acc_h, p.acc_v) for p in project.points),
             "errors": {p.name: {**dict(zip("enz", np.subtract(
                 r.points[p.name].computed, (p.e, p.n, p.z)).tolist())),
                 "cloud": None if heights.get(p.name) is None else heights[p.name] - p.z}
                 for p in project.points if p.name in r.points},
             "lenses": r.model["lenses"], "shift": r.shift, "reprojection": r.reprojection_px,
             "calibration": project.settings["calibration"], "dense": project.settings["dense"],
             "seconds": {"calibration": None if reuse else calibrated - began,
                         "dense": done - calibrated}}
    record.write_text(json.dumps(found, indent=1))
    return found


def report() -> str:
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(HOME.glob("*.json"))}
    base = [runs[n] for n in BASELINE if n in runs]
    if len(base) < 3:
        return f"Only {len(base)} of 3 baseline runs are there."
    first = base[0]
    allowed, unit = limits(base, first["survey"]), first["unit"]
    show = lambda v: "–" if v is None else f"{v:+.3f}"
    out = [f"# {HOME.name.title()} benchmark", "",
           f"Errors are the result minus the survey, in {unit}. Limits are provisional: they come "
           "from three runs."]
    for name, r in runs.items():
        out += ["", f"## {name}", "", "| Point | Type | E | N | Z | Dense height |",
                "|---|---|---|---|---|---|"]
        for point, x in r["errors"].items():
            note = " (covered)" if point in COVERED else ""
            out.append(f"| {point}{note} | {r['roles'][point]} | "
                       + " | ".join(show(x[a]) for a in AXES) + " |")
        checks = [n for n in r["errors"] if r["roles"][n] == "check"]
        cells = []
        for a in AXES:
            have = [r["errors"][n][a] for n in checks
                    if r["errors"][n][a] is not None and not (a == "cloud" and n in COVERED)]
            cells.append(show(float(np.mean(have)) if have else None))
        out.append("| **Average, check** | | " + " | ".join(cells) + " |")
        out.append("")
        differ = changes(r, allowed)
        for kind, what in differ.items():
            verdict = "Same as the baseline" if not what else "Differs: " + "; ".join(what)
            out.append(f"- {kind.capitalize()}: {verdict}")
        for kind, (value, need, met) in accuracy(r).items():
            out.append(f"- Accuracy, {kind}: RMSE {value:.3f}, required {need:.3f}: "
                       + ("met" if met else "NOT met"))
        out.append("- Lens: " + ", ".join(f"{v:.5g}" for v in r["lenses"][0]))
        for step, seconds in r["seconds"].items():
            usual = np.median([b["seconds"][step] for b in base])
            if seconds is not None:
                slow = " (slower than the baseline)" if seconds > SLOWER * usual else ""
                out.append(f"- Time, {step}: {seconds / 60:.1f} min{slow}")
    return "\n".join(out) + "\n"


def main(args: list[str]) -> None:
    from photogrammetry.core import power

    global HOME, COVERED
    if len(args) < 2 or not args[0].isalnum():
        raise SystemExit(__doc__)
    HOME, COVERED = ROOT / args[0].lower(), COVERED_AT.get(args[0].lower(), set())
    args = args[1:]
    what = args[0]
    if what == "prepare" and len(args) == 2:
        prepare(args[1])
        return
    power.keep_awake(True)
    if what == "baseline":
        for name in BASELINE:
            run(name)
    elif what == "colmap":
        run("colmap", lambda p: p.settings["dense"].update(engine="colmap"), BASELINE[0])
    elif what == "medium":  # Internals Confidence Medium; the baseline has Low
        run("medium", lambda p: p.settings["calibration"].update(internal="leading"), BASELINE[0])
    elif what == "now" and len(args) == 2 and args[1].replace("-", "").isalnum():
        run(args[1])
    elif what != "report":
        raise SystemExit(__doc__)
    text = report()
    (HOME / "report.md").write_text(text, encoding="utf-8")
    power.keep_awake(False)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
