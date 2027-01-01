"""Sort the dense cloud into ground, vegetation, building, noise and everything else.

CSF finds the ground, SMRF gives a second opinion on it, and OpenPointClass tells buildings
from vegetation. Rules then tidy the result, and outlines drawn on the SET layers have the last
word. CSF's ground is grown up slopes and cleared of low objects first. The cloud itself is never
changed: the classes are kept beside it, one for each point.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import laspy
import numpy as np
from scipy import ndimage

from ..core import densereport
from ..core.classes import (BUILDING, GROUND, HIGH, LOW, MEDIUM, NAMES, NOISE, UNCLASSIFIED,
                            file_of, load, stamp)
from ..core.area import Area, outlines
from ..core.project import UNITS, Project

# Outlines drawn on these linework layers set the class of what is inside.
SET_LAYERS = {"SET GROUND": GROUND, "SET BUILDING": BUILDING, "SET VEGETATION": HIGH,
              "SET OTHER": UNCLASSIFIED}

SPACING = 0.08  # metres: the thinned copy that is classified
CELL = 0.25  # metres: building footprints
COARSE = 1.0  # metres: the ground surface that heights are measured from
CHECK = 0.5  # metres: the "check these" map
CHECK_GAP = 2  # a map value: no ground was seen here
CHECK_DIFFER = 1  # the two ground filters disagree here

# Tidying what CSF calls ground (all metres): tried on the Kona and Fairmont sites.
GROW_STEP = 0.12  # ground carries on into the next CELL if it is no higher or lower than this
GROW_LIFT = 0.3  # a cell standing this far over its surroundings holds an object
SEED_LIFT = 0.12  # growing starts only from cells no higher than this over their surroundings
GROW_NEAR = 0.08  # ground points are no higher than this over the ground beside them
STRIP_LIFT = 0.35  # a narrow strip of CSF ground this low is a curb or step, and is kept
OBJECT = 3.0  # "surroundings": objects narrower than this are lifted out

# Walls taken back out of the ground (metres).
WALL_CELL = 0.1
WALL_WIDE = 1.5  # anything narrower than this that stands up is a wall or an object
WALL_STAND = 0.25  # by this much or more: curbs stay
WALL_BESIDE = 1.5  # beside a building, faces steeper than 45 degrees are wall too,
WALL_RISE = 0.3  # from this height over the ground there


def folder() -> Path | None:
    """Where pdal, pcclassify and the model are, if they have been put in the tools folder."""
    named = os.environ.get("PHOTOGRAMMETRY_CLASSIFY")
    root = (Path(named) if named is not None
            else Path(__file__).resolve().parents[3] / "tools" / "classify")
    have = all((root / f).is_file() for f in ("pdal.exe", "pcclassify.exe", "model.bin"))
    return root if have else None


def _run(tools: Path, program: str, arguments: list, progress, share: float, title: str) -> None:
    env = {**os.environ, "OMP_NUM_THREADS": "8", "PDAL_DRIVER_PATH": str(tools),
           "GDAL_DATA": str(tools / "gdal-data"), "PROJ_LIB": str(tools / "proj"),
           "PROJ_DATA": str(tools / "proj"),
           "PATH": str(tools) + os.pathsep + os.environ.get("SystemRoot", "") + r"\System32"}
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([str(tools / program), *map(str, arguments)], env=env,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while process.poll() is None:
                progress(share, title)  # raises when Cancel is pressed
                time.sleep(0.2)
        except BaseException:
            process.kill()
            process.wait()
            raise
        if process.returncode:
            log.seek(0)
            raise RuntimeError(f"{title} failed: "
                               f"{log.read()[-400:].decode('utf-8', 'replace').strip()}")


def _keys(xyz: np.ndarray, span: np.ndarray) -> np.ndarray:
    k = (xyz / SPACING).astype(np.int64)
    return (k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2]


def _thin(cloud: Path, unit: float, progress):
    """One point per SPACING cube: (metres from the corner, colour, sorted keys, corner, span)."""
    with laspy.open(cloud) as reader:
        header = reader.header
        corner = np.floor(np.array(header.mins))
        span = np.ceil((np.array(header.maxs) - corner) * unit / SPACING).astype(np.int64) + 2
        points, colours, keys, done = [], [], [], 0
        for chunk in reader.chunk_iterator(4_000_000):
            xyz = (np.stack([chunk.x, chunk.y, chunk.z], 1) - corner) * unit
            key = _keys(xyz, span)
            _, first = np.unique(key, return_index=True)
            points.append(xyz[first].astype(np.float32))
            colours.append(np.stack([chunk.red, chunk.green, chunk.blue], 1)[first])
            keys.append(key[first])
            done += len(key)
            progress(0.15 * done / header.point_count, "Preparing the point cloud")
    keys = np.concatenate(keys)
    keys, first = np.unique(keys, return_index=True)
    return np.concatenate(points)[first], np.concatenate(colours)[first], keys, corner, span


def _write(path: Path, xyz: np.ndarray, colour: np.ndarray) -> None:
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales, header.offsets = [0.001] * 3, [0.0] * 3
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz.T
    las.red, las.green, las.blue = colour.T
    las.classification = np.ones(len(xyz), np.uint8)
    las.return_number[:] = 1
    las.number_of_returns[:] = 1
    las.write(str(path))


def _cells(xy: np.ndarray, size: float, shape) -> tuple[np.ndarray, np.ndarray]:
    i = np.clip((xy / size).astype(np.int64), 0, None)
    return np.minimum(i[:, 1], shape[0] - 1), np.minimum(i[:, 0], shape[1] - 1)


def _shape(xyz: np.ndarray, size: float) -> tuple[int, int]:
    return int(xyz[:, 1].max() / size) + 1, int(xyz[:, 0].max() / size) + 1


def heights_above(xyz: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Each point's height over the lowest ground near it."""
    if not ground.any():
        return xyz[:, 2] - xyz[:, 2].min()
    shape = _shape(xyz, COARSE)
    low = np.full(shape, np.inf)
    np.minimum.at(low, _cells(xyz[ground], COARSE, shape), xyz[ground, 2])
    empty = np.isinf(low)
    low = low[tuple(ndimage.distance_transform_edt(empty, return_distances=False,
                                                   return_indices=True))]
    at = [xyz[:, 1] / COARSE - 0.5, xyz[:, 0] / COARSE - 0.5]
    return xyz[:, 2] - ndimage.map_coordinates(low, at, order=1, mode="nearest")


def refine_ground(xyz: np.ndarray, csf: np.ndarray) -> np.ndarray:
    """CSF's ground, carried on up slopes its cloth missed and taken off the low things it
    took in: pallets, bins, planters, the foot of a car."""
    shape = _shape(xyz, CELL)
    cells = _cells(xyz, CELL, shape)
    flat = np.ravel_multi_index(cells, shape)
    order = np.lexsort((xyz[:, 2], flat))
    first = order[np.r_[True, flat[order][1:] != flat[order][:-1]]]  # each cell's lowest point
    low = np.zeros(shape)
    have, seed = np.zeros(shape, bool), np.zeros(shape, bool)
    low.ravel()[flat[first]] = xyz[first, 2]
    have.ravel()[flat[first]] = True
    seed.ravel()[flat[first]] = csf[first]
    low = low[tuple(ndimage.distance_transform_edt(~have, return_distances=False,
                                                   return_indices=True))]
    around = ndimage.grey_opening(low, size=int(round(OBJECT / CELL)) | 1)
    allowed = have & (low - around <= GROW_LIFT)

    grown = seed & allowed & (low - around <= SEED_LIFT)
    steps = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    while True:
        more = np.zeros(shape, bool)
        for step in steps:
            beside = np.roll(grown, step, (0, 1))
            apart = np.abs(low - np.roll(low, step, (0, 1)))
            more |= beside & (apart <= GROW_STEP * np.hypot(*step))
        more &= allowed & ~grown
        if not more.any():
            break
        grown |= more
    if not grown.any():
        return csf.copy()

    at = [xyz[:, 1] / CELL - 0.5, xyz[:, 0] / CELL - 0.5]
    nearest = ndimage.distance_transform_edt(~grown, return_distances=False, return_indices=True)
    level = ndimage.map_coordinates(low[tuple(nearest)], at, order=1, mode="nearest")
    # At a step between two pieces of ground, the upper side belongs too.
    upper = ndimage.maximum_filter(np.where(grown, low, -np.inf), 3)
    level = np.maximum(np.maximum(level, low[cells]), upper[cells])
    ground = grown[cells] & (xyz[:, 2] - level <= GROW_NEAR)

    # What CSF had that growing dropped comes back only where it is a narrow strip.
    stands = xyz[:, 2] - ndimage.map_coordinates(around, at, order=1, mode="nearest")
    lost = csf & ~ground & (stands <= STRIP_LIFT)
    fine = _shape(xyz, 0.1)
    fine_cells = _cells(xyz, 0.1, fine)
    held = np.zeros(fine, bool)
    held[fine_cells[0][lost], fine_cells[1][lost]] = True
    wide = ndimage.binary_opening(ndimage.binary_closing(held), iterations=3)
    wide = ndimage.binary_dilation(wide, iterations=3)
    return ground | (lost & ~wide[fine_cells])


def buildings(xyz: np.ndarray, classes: np.ndarray, above: np.ndarray) -> np.ndarray:
    """A building is wide and stands well off the ground. Cars and rocks called building become
    unclassified, and unclassified patches high up inside a roof become building."""
    out = classes.copy()
    roof = out == BUILDING
    if not roof.any():
        return out
    shape = _shape(xyz, CELL)
    cells = _cells(xyz, CELL, shape)
    foot = np.zeros(shape, bool)
    foot[cells[0][roof], cells[1][roof]] = True
    foot = np.pad(foot, 8)
    foot = ndimage.binary_closing(foot, iterations=1)
    # Opening by 1.5 m removes whatever is narrower than about 3 m: cars, sheds' edges.
    labels, count = ndimage.label(ndimage.binary_opening(foot, iterations=6))
    labels = labels[8:-8, 8:-8]
    mine = labels[cells]
    keep = np.zeros(count + 1, bool)
    if count:
        high = ndimage.labeled_comprehension(
            above[roof & (mine > 0)], mine[roof & (mine > 0)], np.arange(1, count + 1),
            lambda h: np.percentile(h, 75), float, 0.0)
        keep[1:] = high >= 2.0  # a slope of rocks stays near the ground
    solid = np.pad(keep[labels], 8)
    near = ndimage.binary_dilation(solid, iterations=8)[8:-8, 8:-8]
    out[roof & ~near[cells]] = UNCLASSIFIED
    inside = ndimage.binary_fill_holes(ndimage.binary_closing(solid, iterations=4))[8:-8, 8:-8]
    out[(out == UNCLASSIFIED) & inside[cells] & (above >= 2.0)] = BUILDING
    return out


def walls(xyz: np.ndarray, ground: np.ndarray, roof: np.ndarray) -> np.ndarray:
    """Which ground points are really wall: a free-standing wall seen from above, or the face
    of a building or of a step right beside one. Level ground on either side is left alone."""
    shape = _shape(xyz, WALL_CELL)
    cells = _cells(xyz, WALL_CELL, shape)

    def grid(pick: np.ndarray, pair, start: float) -> np.ndarray:
        out = np.full(shape, start, np.float32)
        pair.at(out, (cells[0][pick], cells[1][pick]), xyz[pick, 2].astype(np.float32))
        return out

    low = grid(ground, np.minimum, np.inf)
    have = np.isfinite(low)
    if not have.any():
        return np.zeros(len(xyz), bool)
    filled = low[tuple(ndimage.distance_transform_edt(~have, return_distances=False,
                                                      return_indices=True))]
    opened = ndimage.grey_opening(filled, size=int(round(WALL_WIDE / WALL_CELL)) | 1)
    narrow = xyz[:, 2] - opened[cells] > WALL_STAND
    if not roof.any():
        return ground & narrow
    high = ndimage.maximum_filter(grid(ground, np.maximum, -np.inf), 3)
    steep = high - ndimage.minimum_filter(low, 3) > WALL_RISE
    covered = np.zeros(shape, bool)
    covered[cells[0][roof], cells[1][roof]] = True
    near = ndimage.distance_transform_edt(~covered) * WALL_CELL < WALL_BESIDE
    floor = ndimage.minimum_filter(filled, size=int(round(4 / WALL_CELL)) | 1)
    # Not the lip at the top, which belongs to the level ground behind it.
    face = (near[cells] & steep[cells] & (xyz[:, 2] - floor[cells] > WALL_RISE)
            & (xyz[:, 2] < high[cells] - 0.1))
    return ground & (narrow | face)


def vegetation(classes: np.ndarray, above: np.ndarray) -> np.ndarray:
    """Split by height over the ground: under 0.5 m, under 2 m, and taller."""
    out = classes.copy()
    plants = np.isin(out, (LOW, MEDIUM, HIGH))
    out[plants] = np.where(above[plants] < 0.5, LOW, np.where(above[plants] < 2.0, MEDIUM, HIGH))
    return out


def by_hand(project: Project, xyz: np.ndarray, classes: np.ndarray, above: np.ndarray,
            corner: np.ndarray, unit: float) -> np.ndarray:
    """What the outlines on the SET layers say. xyz: metres from corner."""
    out = classes.copy()
    for layer, wanted in SET_LAYERS.items():
        polygons = [(p - corner[:2]) * unit for p in outlines(project, layer)]
        if not polygons:
            continue
        inside = Area(polygons, margin=0.0, cell=0.1).contains(xyz[:, :2])
        if wanted == GROUND:
            # The lowest surface inside the outline, so a tree over it stays a tree.
            shape = _shape(xyz, CHECK)
            low = np.full(shape, np.inf)
            cells = _cells(xyz, CHECK, shape)
            np.minimum.at(low, (cells[0][inside], cells[1][inside]), xyz[inside, 2])
            out[inside & (xyz[:, 2] - low[cells] <= 0.3)] = GROUND
        elif wanted == BUILDING:
            out[inside] = BUILDING
        elif wanted == HIGH:
            plants = inside & (above > 0.2)
            out[plants] = HIGH
            out = np.where(plants, vegetation(out, above), out)
        else:
            out[inside & (classes != GROUND)] = UNCLASSIFIED
    return out


def check_map(xyz: np.ndarray, ground: np.ndarray, second: np.ndarray) -> np.ndarray:
    """A CHECK metre grid, south row first: 0 nothing to do, 1 the filters disagree on the low
    points, 2 no ground was seen."""
    shape = _shape(xyz, CHECK)
    cells = _cells(xyz, CHECK, shape)
    count = lambda pick: np.bincount(np.ravel_multi_index(
        (cells[0][pick], cells[1][pick]), shape), minlength=shape[0] * shape[1]).reshape(shape)
    total, either = count(slice(None)), count(ground | second)
    differ = count(ground != second)
    out = np.zeros(shape, np.uint8)
    out[(total > 0) & (count(ground) == 0)] = CHECK_GAP
    out[(either > 0) & (differ > 0.5 * either)] = CHECK_DIFFER
    return out


def shots(project: Project, xyz: np.ndarray, classes: np.ndarray, corner: np.ndarray,
          unit: float) -> list[dict]:
    """At each field shot: the share of nearby points that are ground, and the ground height
    less the surveyed height, in project units."""
    rows = []
    for p in densereport.surveyed(project):
        at = (np.array([p.e, p.n]) - corner[:2]) * unit
        near = np.flatnonzero((np.abs(xyz[:, 0] - at[0]) < 0.4) & (np.abs(xyz[:, 1] - at[1]) < 0.4))
        near = near[np.hypot(*(xyz[near, :2] - at).T) < 0.4]
        if len(near) < 5:
            continue
        ground = near[classes[near] == GROUND]
        # The height from the closest ground only, or a curb's lower side would be read.
        close = ground[np.hypot(*(xyz[ground, :2] - at).T) < 0.12]
        off = float(np.median(xyz[close, 2]) / unit + corner[2] - p.z) if len(close) and p.uses_height else None
        rows.append({"name": p.name, "role": p.role, "share": len(ground) / len(near),
                     "off": off})
    return rows


def run(project: Project, progress=lambda f, message: None) -> dict:
    """Classify the dense cloud and keep the result beside it. Returns the figures."""
    tools = folder()
    if tools is None:
        raise ValueError("The classification programs aren't in the tools folder.")
    cloud = densereport.cloud_of(project)
    if cloud is None:
        raise ValueError("Run Dense Point Cloud first.")
    began = time.monotonic()
    unit = UNITS[project.crs.unit]
    made = stamp(cloud)
    xyz, colour, keys, corner, span = _thin(cloud, unit, progress)
    with tempfile.TemporaryDirectory(dir=cloud.parent) as temp:
        temp = Path(temp)
        thin = temp / "thin.las"
        _write(thin, xyz, colour)
        same = ["--writers.las.minor_version=2", "--writers.las.dataformat_id=2",
                "--writers.las.scale_x=.001", "--writers.las.scale_y=.001",
                "--writers.las.scale_z=.001"]
        _run(tools, "pdal.exe", ["translate", thin, temp / "csf.las", "csf", *same],
             progress, 0.2, "Finding the ground")
        _run(tools, "pdal.exe", ["translate", thin, temp / "smrf.las", "smrf",
                                 "--filters.smrf.cell=0.5", "--filters.smrf.slope=0.15",
                                 "--filters.smrf.scalar=0.5", "--filters.smrf.threshold=0.15",
                                 "--filters.smrf.window=60", *same],
             progress, 0.35, "Checking the ground a second way")
        _run(tools, "pcclassify.exe", [thin, temp / "opc.las", tools / "model.bin"],
             progress, 0.5, "Finding buildings and vegetation")
        ground = np.asarray(laspy.read(str(temp / "csf.las")).classification) == GROUND
        second = np.asarray(laspy.read(str(temp / "smrf.las")).classification) == GROUND
        found = np.asarray(laspy.read(str(temp / "opc.las")).classification)
    if not len(ground) == len(second) == len(found) == len(xyz):
        raise RuntimeError("The classification programs lost points.")
    progress(0.72, "Tidying the ground")
    ground = refine_ground(xyz, ground)
    progress(0.75, "Tidying the classes")
    classes = np.full(len(xyz), UNCLASSIFIED, np.uint8)
    classes[found == BUILDING] = BUILDING
    classes[np.isin(found, (LOW, MEDIUM, HIGH))] = HIGH
    classes[ground] = GROUND
    above = heights_above(xyz, ground)
    classes[above < -1.0] = NOISE
    classes = buildings(xyz, classes, above)
    wall = walls(xyz, classes == GROUND, classes == BUILDING)
    classes[wall] = np.where(np.isin(found[wall], (LOW, MEDIUM, HIGH)), HIGH, UNCLASSIFIED)
    above = heights_above(xyz, classes == GROUND)
    classes = vegetation(classes, above)
    classes = by_hand(project, xyz, classes, above, corner, unit)

    progress(0.82, "Measuring what to check")
    todo = check_map(xyz, classes == GROUND, second)
    seen = np.zeros(todo.shape, bool)
    seen[_cells(xyz, CHECK, todo.shape)] = True
    figures = {"shots": shots(project, xyz, classes, corner, unit),
               "gap": float((todo == CHECK_GAP).sum() / max(seen.sum(), 1)),
               "differ": float((todo == CHECK_DIFFER).sum() / max(seen.sum(), 1))}

    every = []
    with laspy.open(cloud) as reader:
        total, done = reader.header.point_count, 0
        for chunk in reader.chunk_iterator(4_000_000):
            key = _keys((np.stack([chunk.x, chunk.y, chunk.z], 1) - corner) * unit, span)
            every.append(classes[np.searchsorted(keys, key)])
            done += len(key)
            progress(0.85 + 0.14 * done / total, "Labelling every point")
    every = np.concatenate(every)
    counts = np.bincount(every, minlength=8)
    figures["counts"] = {str(c): int(counts[c]) for c in NAMES}
    figures["seconds"] = time.monotonic() - began
    np.savez_compressed(file_of(cloud), stamp=made, classes=every, figures=json.dumps(figures),
                        check=todo, corner=corner)
    cloud.with_name("dense_classes_auto.npz").unlink(missing_ok=True)  # from before this run
    progress(1.0, "Done")
    return figures


def save_las(project: Project, path: str | Path, progress=lambda f, message: None) -> None:
    """A copy of the dense cloud with the classes written into it."""
    found = load(project)
    if found is None:
        raise ValueError("Classify the point cloud first.")
    classes, done = found[0], 0
    with laspy.open(densereport.cloud_of(project)) as reader:
        with laspy.open(str(path), mode="w", header=reader.header) as writer:
            for chunk in reader.chunk_iterator(4_000_000):
                chunk.classification = classes[done:done + len(chunk)]
                writer.write_points(chunk)
                done += len(chunk)
                progress(done / len(classes), "Saving the classified cloud")
