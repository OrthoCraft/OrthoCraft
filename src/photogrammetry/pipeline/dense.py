"""The dense point cloud: depth for every photo on the GPU, then fused.

Uses OpenMVS, or COLMAP's patch-match stereo as a backup (both C++/CUDA), with this app's
calibrated cameras. COLMAP also straightens the photos for either one.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

from ..core import (classes, denoise, densereport, edgeclean, finedetail, georef, model3d,
                    thin)
from ..core.area import FINE, FINE_CELL, Area, outlines
from ..core.options import DenseOptions
from ..core.project import UNITS, Products, Project, Results
from .. import native
from . import depthmaps, fusion, openmvs
from .ortho import _cameras, _tie_points
from .sfm import gpu_colmap

GPU_JOIN = True  # join OpenMVS's depth maps with our own GPU code: see fusion.py
REPEATED = 1.2  # blocks sharing this many times the photos get each depth map measured once
SOURCES = 5  # neighbouring photos each depth map is matched against
_POINT = np.dtype([("xyz", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)])
SHARE_POINTS = 40_000_000  # points whose cubes are settled together in memory


def run(project: Project, folder: Path, progress, longest: int = 0,
        keep_work: bool = False, patch_only: bool = False) -> tuple[Products, Results]:
    """folder is the calibration's working folder. longest: photo size to match at,
    in pixels on the long side; 0 to go by the project's Image Scale. patch_only: measure just
    the FINE outlines and swap their points into the cloud there already is."""
    results = project.results
    if not results.model or results.simulated or not (folder / "model.npz").exists():
        raise ValueError("Run Calibration first.")
    program = gpu_colmap()
    if program is None:
        raise ValueError("The Dense Point Cloud needs the GPU build of COLMAP in the tools folder.")
    cameras = _cameras(project)
    if len(cameras) < 3:
        raise ValueError("The calibrated photos can't be found. Use Relink Photos on the Photos page.")
    options = DenseOptions.of(project)
    programs = openmvs.folder() if options.engine == "openmvs" else None
    if options.engine == "openmvs" and programs is None:
        raise ValueError("OpenMVS isn't in the tools folder. Set Engine to COLMAP in the Dense "
                         "Point Cloud settings.")
    area = Area.of(project, np.array(results.model["origin"], float))
    if area:
        seeing = _see(folder, cameras, area)
        if seeing.sum() < 3:
            raise ValueError("Fewer than 3 photos see the drawn area. Check the outline on the "
                             "AREA layer, or delete it to process the whole site.")
    longest = longest or round(max(max(p.width, p.height) for p in project.photos) * options.scale)
    out = folder.parent / "dense"
    if patch_only:
        existing = Path(project.products.dense or "")
        if not existing.is_file():
            raise ValueError("Run Dense Point Cloud first.")
        if not programs or not outlines(project, FINE):
            raise ValueError("Draw a Fine Detail outline first, with the OpenMVS engine.")
        if longest >= round(max(max(p.width, p.height) for p in project.photos)):
            raise ValueError("Image Scale is already full size, so there is no finer detail to add.")
    work = out / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    progress(0.0, "Preparing the calibrated cameras")
    root = Path(os.path.commonpath([str(Path(path).parent) for path, *_ in cameras]))
    size = {Path(p.path).name: (p.width, p.height) for p in project.photos}

    def straighten(mine: list, into: Path, start: float, end: float, title: str,
                   longest: int = longest) -> Path:
        """Undistorted copies of these cameras' photos, with their model."""
        sparse = into / "sparse"
        sparse.mkdir(parents=True)
        _write_model(sparse, folder, mine, root, size)
        stereo = into / "stereo_images"
        _run(program, ["image_undistorter", "--image_path", root, "--input_path", sparse,
                       "--output_path", stereo, "--max_image_size", longest],
             progress, start, end, title)
        return stereo

    fused = work / "fused.ply"
    origin = np.array(results.model["origin"], float)
    # Outlines on the FINE layer are measured again on the full size photos.
    fine = Area.of(project, origin, FINE, margin=options.blend + 1.0) if programs else None
    full = round(max(max(p.width, p.height) for p in project.photos))
    if fine and (longest >= full or _see(folder, cameras, fine).sum() < 3):
        fine = None
    if patch_only and not fine:
        raise ValueError("Fewer than 3 photos see the Fine Detail outline.")
    detail = work / "fine.ply"
    # Depth is measured a little past the outline so its edge is complete; the saved points
    # stop at the line.
    cut = Area.of(project, origin, margin=0.0, cell=FINE_CELL)
    if programs:
        begin = 0.0 if patch_only else 0.6
        if not patch_only:
            most = progress
            if fine:  # the patches take the second part of the run
                most = lambda f, m: progress(begin * f, m)
            _openmvs(programs, straighten, folder, cameras, options, longest, work, fused, most,
                     area)
        if fine:
            (work / "fine").mkdir()
            scale = full / longest * options.scale
            _openmvs(programs, partial(straighten, longest=full), folder, cameras, options, full,
                     work / "fine", detail,
                     lambda f, m: progress(begin + (0.97 - begin) * f, f"Fine detail: {m}"), fine,
                     limit=max(int(openmvs.BLOCK_PHOTOS * (0.5 / scale) ** 2), 12),
                     smallest=openmvs.FINE_SMALLEST, patch=_patch(folder, cameras, fine))
    else:
        stereo = straighten([c for c, sees in zip(cameras, seeing) if sees] if area else cameras, work, 0.0, 0.08, "Straightening photos")
        _colmap(program, stereo, fused, options, longest, progress)

    progress(0.97, "Saving the dense point cloud")
    cloud = out / "dense.las"
    unit = UNITS[project.crs.unit]
    # Fine Detail outlines that gave no fine points: the points there stay as they were, and
    # the window reads their names from here to say so.
    project.settings.pop("fine_missed", None)
    polygons = [(p - origin[:2]) * unit for p in outlines(project, FINE)] if fine else []
    measured = [f for _, f in finedetail.outlines(project)]
    if patch_only:
        near = options.spacing(results.gsd)  # thinned like the rest
        good = _add_patch(Path(project.products.dense), detail, polygons, options.blend,
                   origin, unit, _fine_spacing(options, results.gsd, unit, longest, full),
                   options.noise, progress,
                   near if options.thin and options.fine_points != "all" else 0.0,
                   georef.wkt(project.crs), cut,
                   [(p.name, p.e, p.n) for p in densereport.surveyed(project)])
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
        _say_missed(project, measured, good)
        if not any(good):  # the cloud wasn't touched
            return Products(**vars(project.products)), results
        before = finedetail.measured(project.products.dense)
        finedetail.record(project.products.dense, project,
                          [finedetail.key(f) for f, found in zip(measured, good)
                           if not found and finedetail.key(f) not in before])
        if options.edge_cleanup == "off":
            classes.noise_file(Path(project.products.dense)).unlink(missing_ok=True)
        else:  # only around the outlines, where the points changed
            swapped = np.vstack([p for p, found in zip(outlines(project, FINE), good) if found])
            reach = options.blend / unit
            edgeclean.run(Path(project.products.dense), project.crs.unit, options.edge_cleanup,
                          lambda f, m: progress(0.99, m),
                          (*(swapped.min(0) - reach), *(swapped.max(0) + reach)))
        return Products(**vars(project.products)), results
    # High keeps everything fused; the others keep one point per square of this size (metres).
    # OpenMVS repeats points where blocks meet, so it always keeps one per spacing.
    apart = options.spacing(results.gsd) * unit if programs or options.pixels() > 1 else 0.0
    raw = denoise.raw_path(cloud)
    raw.unlink(missing_ok=True)  # it belongs to the previous run
    denoise.removed_path(cloud).unlink(missing_ok=True)
    model3d.view_file(cloud).unlink(missing_ok=True)  # what the 3D viewer had prepared
    thin.record_path(cloud).unlink(missing_ok=True)
    made = cloud if options.noise == "off" else raw
    good = _found_in(fused, detail, polygons) if fine else []
    ramp = _areas_of([p for p, found in zip(polygons, good) if found])
    if fine:
        _say_missed(project, measured, good)
    if ramp:
        closer = _fine_spacing(options, results.gsd, unit, longest, full)
        count = _to_las([(fused, apart, ramp, False), (detail, closer, ramp, True)], made, origin,
                        unit, area=cut, blend=options.blend, wkt=georef.wkt(project.crs))
    else:
        count = _to_las(fused, made, origin, unit, apart, cut, wkt=georef.wkt(project.crs))
    if not count:
        raise RuntimeError("No dense points came out. Check the photos overlap.")
    if made != cloud:
        _, removed = denoise.clean_las(raw, cloud, options.noise, unit,
                                       options.spacing(results.gsd) * unit,
                                       lambda _f, _m: progress(0.98, "Removing noise"))
        denoise.removed_path(cloud).write_text(json.dumps(removed))
        raw.unlink()  # as large as the cloud itself, so it isn't kept
    if options.thin:
        record: dict = {}
        thin.thin_las(cloud, unit, options.spacing(results.gsd),
                      lambda f, m: progress(0.98 + 0.02 * f, m),
                      [(p.name, p.e, p.n) for p in densereport.surveyed(project)], record,
                      keep_all=(Area.of(project, origin, FINE, margin=0.0)
                                if fine and options.fine_points == "all" else None),
                      origin=origin)
        record["area_outlines"] = len(outlines(project)) if area else 0
        record["fine_outlines"] = len(outlines(project, FINE)) if fine else 0
        thin.record_path(cloud).write_text(json.dumps(record))
    classes.noise_file(cloud).unlink(missing_ok=True)  # it belongs to the previous cloud
    finedetail.record_path(cloud).unlink(missing_ok=True)
    if fine:
        finedetail.record(cloud, project, [finedetail.key(f)
                                           for f, found in zip(measured, good) if not found])
    if options.edge_cleanup != "off":
        edgeclean.run(cloud, project.crs.unit, options.edge_cleanup,
                      lambda f, m: progress(0.99, m))
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    products = Products(**vars(project.products))
    products.dense = str(cloud)
    return products, results


def _openmvs(programs: Path, straighten, folder: Path, cameras: list, options, longest: int,
             work: Path, fused: Path, progress, area: Area | None = None,
             limit: int = openmvs.BLOCK_PHOTOS, smallest: float = openmvs.SMALLEST,
             patch: np.ndarray | None = None) -> None:
    """Depth and fusion with OpenMVS, block by block, into one PLY."""
    with np.load(folder / "model.npz") as data:
        names, cam, point, xy = (data[k] for k in ("names", "obs_cam", "obs_point", "obs_xy"))
    ties, ids = _tie_points(folder, cameras, numbered=True)
    index = {name: i for i, (_, name, *_) in enumerate(cameras)}
    cam = np.array([index.get(Path(str(n)).name, -1) for n in names])[cam]
    number = np.full(int(point.max()) + 1, -1)
    number[ids] = np.arange(len(ids))
    keep = (cam >= 0) & (number[point] >= 0)
    centres = np.array([c[3][:2] for c in cameras])
    ties, seen, only = ties[:, :2], number[point], None
    if area:  # plan the blocks over the area's ground alone
        inside = area.contains(ties)
        keep &= inside[np.maximum(seen, 0)]
        seen = (np.cumsum(inside) - 1)[np.maximum(seen, 0)]
        ties = ties[inside]
        only = np.bincount(cam[keep], minlength=len(cameras)) >= openmvs.SEEN
    blocks = openmvs.plan_blocks(ties, cam[keep], seen[keep], centres, limit, only, smallest)

    used = np.unique(np.concatenate([photos for _, photos in blocks]))
    shared = _shared(len(cameras), cam[keep], seen[keep])
    # Measure each photo once if blocks would repeat many, and the disk has room for the maps.
    repeated = sum(len(photos) for _, photos in blocks) / len(used)
    room = len(used) * longest * longest * 0.75 * 26  # bytes, all maps at once
    joiner = GPU_JOIN and native.can_fuse()
    once = (joiner or repeated > REPEATED) and shutil.disk_usage(work).free > 1.3 * room

    maps = work / "maps"
    begun = 0.02
    if once:
        # The share of the run that goes on measuring depth, when it is done apart from joining.
        share = 0.88 if joiner else 0.6
        _measure_once(programs, straighten, cameras, options, longest, work, maps, used, centres,
                      shared, 0.02, 0.02 + share, progress, patch, pictures=joiner)
        begun = 0.02 + share

    header = "ply\nformat binary_little_endian 1.0\nelement vertex {:012d}\nend_header\n"
    total = 0
    with open(fused, "wb") as sink:
        sink.write(header.format(0).encode())
        if once and joiner:
            top = sink.tell()
            try:
                total = fusion.join(maps, used, centres, shared,
                                    np.bincount(cam[keep], minlength=len(cameras)), sink, _POINT,
                                    options.min_matches,
                                    lambda f: progress(begun + (0.97 - begun) * f,
                                                       "Joining the depth maps"))
                shutil.rmtree(maps, ignore_errors=True)
                blocks = []
            except (RuntimeError, MemoryError, OSError) as exc:  # OpenMVS can still join them
                print(f"Joining on the graphics card failed, using OpenMVS: {exc}", file=sys.stderr)
                sink.seek(top)
                sink.truncate()
        for i, (rect, photos) in enumerate(blocks):
            title = f"Block {i + 1} of {len(blocks)}" if len(blocks) > 1 else "Dense matching"
            a, b = (begun + (0.97 - begun) * k / len(blocks) for k in (i, i + 1))
            into = work / f"block{i}"
            stereo = straighten([cameras[k] for k in photos], into, a, a + 0.08 * (b - a),
                                f"{title}: straightening photos")
            if patch is not None:
                _crop(stereo, patch)
            openmvs.make_scene(programs, stereo, progress, a + 0.08 * (b - a), title)
            number = {int(k): local for local, k in enumerate(photos)}
            have = [k for k in number if once and (maps / f"{k}.dmap").exists()]
            for again in (False, True):
                for stale in stereo.glob("depth*.dmap"):
                    stale.unlink()
                for k in have:
                    depthmaps.copy(maps / f"{k}.dmap", stereo / f"depth{number[k]:04d}.dmap",
                                   number)
                try:
                    total += openmvs.densify(programs, stereo, sink, options, longest, _POINT,
                                             rect, progress, a + 0.08 * (b - a), b, title,
                                             bool(have))
                    break
                except RuntimeError:  # OpenMVS has crashed once in a while and then passed
                    if again:
                        raise
            shutil.rmtree(into, ignore_errors=True)  # its depth maps are large
            if once:  # drop the maps no later block needs
                later = {int(k) for _, more in blocks[i + 1:] for k in more}
                for k in set(map(int, photos)) - later:
                    (maps / f"{k}.dmap").unlink(missing_ok=True)
        sink.seek(0)
        sink.write(header.format(total).encode())


def _measure_once(programs: Path, straighten, cameras: list, options, longest: int, work: Path,
                  maps: Path, used: np.ndarray, centres: np.ndarray, shared: np.ndarray,
                  start: float, end: float, progress, patch: np.ndarray | None = None,
                  pictures: bool = False) -> None:
    """The depth map of every photo in used, as maps/<its number>.dmap.

    pictures also keeps the straightened photos, as maps/<number>.jpg or whatever they are."""
    maps.mkdir()
    wanted = set(map(int, used))
    parts = depthmaps.groups(used, centres, shared)
    for i, (mine, scene) in enumerate(parts):
        title = f"Depth {i + 1} of {len(parts)}" if len(parts) > 1 else "Measuring depth"
        a, b = (start + (end - start) * k / len(parts) for k in (i, i + 1))
        into = work / f"group{i}"
        stereo = straighten([cameras[k] for k in scene], into, a, a + 0.08 * (b - a),
                            f"{title}: straightening photos")
        if patch is not None:
            _crop(stereo, patch)
        openmvs.make_scene(programs, stereo, progress, a + 0.08 * (b - a), title)
        openmvs.measure(programs, stereo, options, longest, progress, a + 0.08 * (b - a), b,
                        title)
        everyone = {local: int(k) for local, k in enumerate(scene)}
        for local, k in enumerate(scene):
            made = stereo / f"depth{local:04d}.dmap"
            if int(k) in mine and int(k) in wanted and made.exists():
                depthmaps.copy(made, maps / f"{int(k)}.dmap", everyone)
                if pictures:
                    picture = stereo / depthmaps.picture(made)
                    shutil.move(picture, maps / f"{int(k)}{picture.suffix}")
        shutil.rmtree(into, ignore_errors=True)


# An outline with fewer fine points than this share of the points already there wasn't measured.
FOUND = 0.5
# Pixels on a side kept of a photo that shows none of a patch.
SMALL_CROP = 256
# In a patch, a cluster is noise only if it is also under this share of its outline's ground.
PATCH_SHARE = 0.1


def _ground(polygon: np.ndarray) -> float:
    """The area of an outline seen from above."""
    x, y = (polygon - polygon[0]).T
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _areas_of(polygons: list) -> Area | None:
    return Area(polygons, margin=0.0, cell=FINE_CELL) if polygons else None


def _count(xy_chunks, polygons: list) -> np.ndarray:
    """How many of the points fall inside each polygon."""
    areas = [_areas_of([p]) for p in polygons]
    total = np.zeros(len(polygons), np.int64)
    for xy in xy_chunks:
        total += [a.contains(xy).sum() for a in areas]
    return total


def _found(fine: np.ndarray, there: np.ndarray) -> list[bool]:
    return [bool(n > 0 and n >= FOUND * was) for n, was in zip(fine, there)]


def _found_in(fused: Path, detail: Path, polygons: list) -> list[bool]:
    """Which outlines the full size photos gave points for, in a full run's fused files."""
    def chunks(ply):
        points, _ = _read_ply(ply, 0.0, None, None, False)
        for at in range(0, 0 if points is None else len(points), 2_000_000):
            yield points["xyz"][at:at + 2_000_000]

    return _found(_count(chunks(detail), polygons), _count(chunks(fused), polygons))


def _say_missed(project: Project, measured: list, good: list[bool]) -> None:
    missed = [f.name or "an outline" for f, found in zip(measured, good) if not found]
    if missed:
        project.settings["fine_missed"] = missed


def _add_patch(cloud: Path, detail: Path, polygons: list, blend: float, origin: np.ndarray,
               unit: float, closer: float, noise: str, progress, thinned: float = 0.0,
               wkt: str = "", cut: Area | None = None, marks=()) -> list[bool]:
    """Swap the fine points into a finished cloud, and into its unfiltered copy if it has one.

    polygons are the outlines, in metres from origin. Returns which of them got fine points;
    the others keep the points they had. The classes carry over, and the new points have none."""
    import laspy

    def chunks(path):
        with laspy.open(path) as reader:
            for chunk in reader.chunk_iterator(2_000_000):
                yield (np.column_stack([chunk.x, chunk.y]) - origin[:2]) * unit

    fine = detail.with_suffix(".las")
    ramp = _areas_of(polygons)
    if not _to_las([(detail, closer, ramp, True)], fine, origin, unit, area=cut, blend=blend):
        return [False] * len(polygons)
    cleaned = fine
    if noise != "off":
        cleaned = detail.with_name("fine_clean.las")
        # A patch is often smaller than the smallest cluster kept in a whole site, which
        # would remove all of it.
        smallest = min(map(_ground, polygons))
        denoise.clean_las(fine, cleaned, noise, unit, closer, most=PATCH_SHARE * smallest)
    if thinned:  # the point spacing of the rest of the cloud, in its units
        thin.thin_las(cleaned, unit, thinned, marks=marks)
    good = _found(_count(chunks(cleaned), polygons), _count(chunks(cloud), polygons))
    if not any(good):
        return good
    ramp = _areas_of([p for p, found in zip(polygons, good) if found])
    held, stayed, added_count = classes.held(cloud), [], 0
    marked, level = classes.noise(cloud), classes.noise_level(cloud)[0]
    raw = denoise.raw_path(cloud)
    targets = [(cloud, cleaned)] + ([(raw, fine)] if raw.exists() else [])
    written = []
    for target, added in targets:
        part = target.with_name(target.stem + ".part.las")  # never leave a half-written cloud
        with laspy.open(target) as old:
            header = copy.deepcopy(old.header)
        georef.stamp(header, wkt)  # clouds from before this was recorded gain it here
        with laspy.open(target) as old, laspy.open(part, mode="w", header=header) as writer:
            luck = np.random.default_rng(0)
            for chunk in old.chunk_iterator(2_000_000):
                xy = (np.column_stack([chunk.x, chunk.y]) - origin[:2]) * unit
                stay = luck.random(len(chunk)) >= ramp.share(xy, blend)
                if target == cloud:
                    stayed.append(stay)
                writer.write_points(chunk[stay])
                progress(0.98, "Merging the fine points")
            with laspy.open(added) as new:
                for chunk in new.chunk_iterator(2_000_000):
                    xy = (np.column_stack([chunk.x, chunk.y]) - origin[:2]) * unit
                    chunk = chunk[ramp.share(xy, blend) > 0]  # none by a missed outline
                    if target == cloud:
                        added_count += len(chunk)
                    record = laspy.ScaleAwarePointRecord.zeros(len(chunk), header=old.header)
                    record.x, record.y, record.z = chunk.x, chunk.y, chunk.z
                    record.red, record.green, record.blue = chunk.red, chunk.green, chunk.blue
                    writer.write_points(record)
        written.append((part, target))
    for part, target in written:
        part.replace(target)
    if held:
        classes.carry(cloud, held, np.concatenate(stayed), added_count)
    if marked is not None:  # the strays found before, less the points replaced
        marked = np.concatenate([marked[np.concatenate(stayed)], np.zeros(added_count, bool)])
        classes.save_noise(cloud, classes.stamp(cloud), marked, level)
    return good


def _fine_spacing(options, gsd: float, unit: float, longest: int, full: int) -> float:
    """Metres between the points kept from the full size photos."""
    apart = options.spacing(gsd) * unit
    return apart if options.fine_points == "fewer" else apart * longest / full


def _patch(folder: Path, cameras: list, area: Area) -> np.ndarray:
    """The tie points on a fine patch's ground, in metres from the origin."""
    ties = _tie_points(folder, cameras)
    return ties[area.contains(ties)]


def _crop(stereo: Path, patch: np.ndarray) -> None:
    """Cut each undistorted photo down to the part that shows the patch.

    The pixels are unchanged, so depth is measured as finely as before, without the time
    spent on the rest of each photo. Each photo gets its own camera, with its centre moved."""
    import pycolmap
    from PIL import Image

    sparse = stereo / "sparse"
    model = pycolmap.Reconstruction(str(sparse))
    boxes = {}
    for number, image in model.images.items():
        camera = image.camera
        pose = image.cam_from_world()
        seen = patch @ pose.rotation.matrix().T + pose.translation
        seen = seen[seen[:, 2] > 0]
        size = np.array((camera.width, camera.height))
        if len(seen):
            at = camera.img_from_cam(seen)
            pad = 0.04 * size.max()
            low = np.clip(at.min(0) - pad, 0, size - 1).astype(int)
            high = np.clip(at.max(0) + pad, low + 1, size).astype(int)
        else:  # it doesn't show the patch: as little of it as will do
            low = (size - SMALL_CROP) // 2
            high = low + SMALL_CROP
        boxes[number] = low, high
    cameras, images = [], []
    for number, image in sorted(model.images.items()):
        low, high = boxes[number]
        fx, fy, cx, cy = _pinhole(image.camera)
        w, h = high - low
        cameras.append(f"{number} PINHOLE {w} {h} {fx:.12g} {fy:.12g} "
                       f"{cx - low[0]:.12g} {cy - low[1]:.12g}")
        pose = image.cam_from_world()
        x, y, z, qw = pose.rotation.quat
        t = pose.translation
        images.append(f"{number} {qw:.12f} {x:.12f} {y:.12f} {z:.12f} "
                      f"{t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {number} {image.name}")
        images.append(" ".join(
            f"{p.xy[0] - low[0]:.3f} {p.xy[1] - low[1]:.3f} "
            f"{p.point3D_id if p.has_point3D() else -1}" for p in image.points2D))
        path = stereo / "images" / image.name
        with Image.open(path) as picture:
            part = picture.crop((*map(int, low), *map(int, high)))
        part.save(path, quality=100, subsampling=0)
    points = []
    for number, point in model.points3D.items():
        track = " ".join(f"{e.image_id} {e.point2D_idx}" for e in point.track.elements)
        x, y, z = point.xyz
        r, g, b = point.color
        points.append(f"{number} {x:.4f} {y:.4f} {z:.4f} {r} {g} {b} {point.error:.4f} {track}")
    for old in sparse.iterdir():
        if old.suffix in (".bin", ".txt"):
            old.unlink()
    (sparse / "cameras.txt").write_text("\n".join(cameras) + "\n")
    (sparse / "images.txt").write_text("\n".join(images) + "\n")
    (sparse / "points3D.txt").write_text("\n".join(points) + "\n")


def _pinhole(camera) -> tuple[float, float, float, float]:
    """fx, fy, cx, cy of an undistorted photo's camera."""
    if camera.model.name != "PINHOLE":
        raise RuntimeError(f"The straightened photos have a {camera.model.name} camera.")
    return tuple(float(v) for v in camera.params)


def _shared(cameras: int, cam: np.ndarray, point: np.ndarray) -> np.ndarray:
    """How many tie points each pair of photos both see."""
    seen = coo_matrix((np.ones(len(cam), np.float32), (point, cam)),
                      shape=(int(point.max()) + 1, cameras)).tocsr()
    seen.data[:] = 1
    both = (seen.T @ seen).toarray()
    np.fill_diagonal(both, 0)
    return both


def _see(folder: Path, cameras: list, area: Area) -> np.ndarray:
    """Which cameras see enough tie points inside the area."""
    with np.load(folder / "model.npz") as data:
        names, cam, point = (data[k] for k in ("names", "obs_cam", "obs_point"))
    ties, ids = _tie_points(folder, cameras, numbered=True)
    index = {name: i for i, (_, name, *_) in enumerate(cameras)}
    cam = np.array([index.get(Path(str(n)).name, -1) for n in names])[cam]
    number = np.full(int(point.max()) + 1, -1)
    number[ids] = np.arange(len(ids))
    inside = area.contains(ties)
    at = number[point]
    keep = (cam >= 0) & (at >= 0) & inside[np.maximum(at, 0)]
    return np.bincount(cam[keep], minlength=len(cameras)) >= openmvs.SEEN


def _colmap(program: Path, stereo: Path, fused: Path, options, longest: int, progress) -> None:
    """Depth and fusion with COLMAP."""
    radius = (options.window - 1) // 2
    # A small window needs every pixel in it; a large one can skip every other one.
    step = 1 if options.window < 9 else 2
    # Asking for many agreeing photos needs more neighbours to choose from.
    sources = SOURCES if options.min_matches <= 4 else SOURCES + 3
    config = stereo / "stereo" / "patch-match.cfg"
    config.write_text(config.read_text().replace("__auto__, 20", f"__auto__, {sources}"))
    _run(program, ["patch_match_stereo", "--workspace_path", stereo,
                   "--PatchMatchStereo.max_image_size", longest,
                   "--PatchMatchStereo.window_step", step,
                   "--PatchMatchStereo.window_radius", radius, "--PatchMatchStereo.num_iterations", 4,
                   "--PatchMatchStereo.cache_size", 16,
                   # A second pass that checks each photo's depths against its neighbours':
                   # about twice the time, with much less noise on roofs and flat ground.
                   "--PatchMatchStereo.geom_consistency", int(options.cross_check),
                   "--PatchMatchStereo.filter_min_ncc", 0.2],
         progress, 0.08, 0.85, "Measuring depth")
    _run(program, ["stereo_fusion", "--workspace_path", stereo, "--output_path", fused,
                   "--input_type", "geometric" if options.cross_check else "photometric",
                   "--StereoFusion.min_num_pixels", options.min_matches, "--StereoFusion.cache_size", 16],
         progress, 0.85, 0.97, "Joining the depth maps")


def _run(program: Path, arguments: list, progress, start: float, end: float, title: str) -> None:
    """One COLMAP command. Stops it if progress raises (the Cancel button)."""
    process = subprocess.Popen([str(program), *map(str, arguments)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                               errors="replace",
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    tail: list[str] = []
    try:
        progress(start, title)
        for line in process.stdout:
            tail = [*tail[-20:], line]
            counted = re.search(r"(?:view|image)\D{0,3}(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
            if not counted:
                continue
            i, n = int(counted[1]), int(counted[2])
            progress(start + (end - start) * i / n, f"{title}: {i} of {n} photos")
    except BaseException:
        process.kill()
        raise
    finally:
        process.wait()
    if process.returncode:
        sys.stderr.write("".join(tail))
        if any("out of memory" in line.lower() for line in tail):
            raise MemoryError("CUDA out of memory: try a smaller Image Scale.")
        raise RuntimeError(f"{title} failed (code {process.returncode}).")


def _write_model(sparse: Path, folder: Path, cameras: list, root: Path, size: dict) -> None:
    """This app's cameras and tie points, in COLMAP's text format."""
    with np.load(folder / "model.npz") as data:
        names, cam, point, xy = (data[k] for k in ("names", "obs_cam", "obs_point", "obs_xy"))
        colour = data["colour"]
    index = {name: i for i, (_, name, *_) in enumerate(cameras)}
    cam = np.array([index.get(Path(str(n)).name, -1) for n in names])[cam]
    keep = cam >= 0
    cam, point, xy = cam[keep], point[keep], xy[keep].astype(float)
    xyz, ids = _tie_points(folder, cameras, numbered=True)

    lenses: dict[tuple, int] = {}
    camera_lines, image_lines = [], []
    number = np.full(int(point.max()) + 1, -1)
    number[ids] = np.arange(len(ids))
    tracks: list[list[str]] = [[] for _ in ids]
    for i, (path, photo, R, C, lens) in enumerate(cameras, 1):
        key = tuple(np.round(lens, 9))
        if key not in lenses:
            lenses[key] = len(lenses) + 1
            fx, fy, cx, cy, k1, k2, p1, p2 = lens[:8]
            k3 = lens[8] if len(lens) > 8 else 0.0
            values = (fx, fy, cx, cy, k1, k2, p1, p2, k3, 0, 0, 0)
            width, height = size[photo]
            camera_lines.append(f"{lenses[key]} FULL_OPENCV {width} {height} "
                                + " ".join(f"{v:.12g}" for v in values))
        q = Rotation.from_matrix(R).as_quat()  # x, y, z, w
        t = -R @ C
        name = Path(path).relative_to(root).as_posix()
        image_lines.append(f"{i} {q[3]:.12f} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} "
                           f"{t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {lenses[key]} {name}")
        mine = np.flatnonzero((cam == i - 1) & (number[point] >= 0))
        for j, row in enumerate(mine):
            tracks[number[point[row]]].append(f"{i} {j}")
        image_lines.append(" ".join(f"{xy[row, 0]:.3f} {xy[row, 1]:.3f} {number[point[row]] + 1}"
                                    for row in mine))
    (sparse / "cameras.txt").write_text("\n".join(camera_lines) + "\n")
    (sparse / "images.txt").write_text("\n".join(image_lines) + "\n")
    with open(sparse / "points3D.txt", "w") as f:
        for k, (position, shade) in enumerate(zip(xyz, colour[ids])):
            f.write(f"{k + 1} {position[0]:.4f} {position[1]:.4f} {position[2]:.4f} "
                    f"{shade[0]} {shade[1]} {shade[2]} 0.5 {' '.join(tracks[k])}\n")


def _one_per_cell(points: np.ndarray, size: float, work: Path | None = None) -> np.ndarray:
    """Which points to keep so that there is one in each cube of the given size: the first.

    A large cloud is sorted into shares on disk (in work) by cube, and each share is settled
    on its own, so memory does not grow with the number of points."""
    shares = 1 if work is None else -(-len(points) // SHARE_POINTS) or 1
    pair = np.dtype([("key", np.int64), ("row", np.int64)])

    def found(at: int) -> np.ndarray:
        cell = np.floor(points["xyz"][at:at + 2_000_000] / size).astype(np.int64) + (1 << 20)
        key = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
        key, first = np.unique(key, return_index=True)
        out = np.empty(len(key), pair)
        out["key"], out["row"] = key, first + at
        return out

    def settled(pairs: np.ndarray) -> np.ndarray:
        _, first = np.unique(pairs["key"], return_index=True)  # rows come in order
        return pairs["row"][first]

    starts = range(0, len(points), 2_000_000)
    if shares == 1:
        return np.sort(settled(np.concatenate([found(at) for at in starts])))
    files = [work / f"cells{i}.bin" for i in range(shares)]
    handles = [open(f, "wb") for f in files]
    try:
        for at in starts:
            pairs = found(at)
            # Mix the key first: its low bits are the height alone.
            share = ((pairs["key"].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
                     >> np.uint64(32)) % np.uint64(shares)
            for i, handle in enumerate(handles):
                pairs[share == i].tofile(handle)
    finally:
        for handle in handles:
            handle.close()
    keep = np.zeros(len(points), bool)
    for file in files:
        keep[settled(np.fromfile(file, pair))] = True
        file.unlink()
    return np.flatnonzero(keep)


def _to_las(ply, cloud: Path, origin: np.ndarray, unit: float, apart: float = 0.0,
            area: Area | None = None, blend: float = 0.0, wkt: str = "") -> int:
    """Fused points (metres from the origin) to a LAS file in project coordinates.

    ply is one file, or several as (file, spacing, fine outlines, whether these are the fine
    points): inside the outlines the fine points are used, outside them the others, and
    across the edge a mix of both that shifts evenly from one to the other."""
    import laspy

    parts = ply if isinstance(ply, list) else [(ply, apart, None, False)]
    chosen = []
    for file, spacing, ramp, detail in parts:
        points, keep = _read_ply(file, spacing, area, ramp, detail, blend)
        if points is not None and (keep is None or len(keep)):
            chosen.append((points, keep))
    total = sum(len(points) if keep is None else len(keep) for points, keep in chosen)
    if not total:
        return 0
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets, header.scales = np.floor(origin), [0.001] * 3
    georef.stamp(header, wkt)
    # Written beside the old cloud and swapped in, so a crash leaves the old one whole.
    made = cloud.with_name(cloud.stem + ".part" + cloud.suffix)
    try:
        with laspy.open(made, mode="w", header=header) as writer:
            for points, keep, at in ((points, keep, at) for points, keep in chosen
                                     for at in range(0, len(points) if keep is None else len(keep),
                                                     2_000_000)):
                part = (points[at:at + 2_000_000] if keep is None
                        else points[keep[at:at + 2_000_000]])
                record = laspy.ScaleAwarePointRecord.zeros(len(part), header=header)
                xyz = part["xyz"].astype(float) / unit + origin
                record.x, record.y, record.z = xyz.T
                record.red, record.green, record.blue = (
                    part["rgb"][:, i].astype(np.uint16) * 257 for i in range(3))
                writer.write_points(record)
        os.replace(made, cloud)
    finally:
        made.unlink(missing_ok=True)
    del points
    return total


def _read_ply(ply: Path, apart: float, area: Area | None, ramp: Area | None, detail: bool,
              blend: float = 0.0):
    """(the points of a fused file, which of them to use or None for all), or (None, None)."""
    if not ply.exists():
        return None, None
    with open(ply, "rb") as f:
        count = 0
        for line in iter(f.readline, b""):
            if line.startswith(b"element vertex"):
                count = int(line.split()[-1])
            if line.strip() == b"end_header":
                break
        start = f.tell()
    if not count:
        return None, None
    points = np.memmap(ply, _POINT, "r", start, shape=(count,))
    keep = _one_per_cell(points, apart, ply.parent) if apart else None
    if area or ramp:
        rows = np.arange(count) if keep is None else keep
        luck = np.random.default_rng(int(detail))
        kept = []
        for at in range(0, len(rows), 2_000_000):
            part = rows[at:at + 2_000_000]
            xyz = points["xyz"][part]
            good = area.contains(xyz) if area else np.ones(len(part), bool)
            if ramp:
                fine = luck.random(len(part)) < ramp.share(xyz, blend)
                good &= fine if detail else ~fine
            kept.append(part[good])
        keep = np.concatenate(kept) if kept else rows
    return points, keep
