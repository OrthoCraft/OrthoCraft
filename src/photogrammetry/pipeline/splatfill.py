"""Splat Fill: an area of the orthomosaic redrawn from a Gaussian splat of just that area.

Photos laid on a height model tear and step along an eave or a gutter. A splat learns such a
place from all the photos as it is, so it is trained on the drawn area and drawn straight down.
Neither the surface model nor the cloud changes.

The training needs torch and gsplat, which live in their own Python (see python()).
"""
import json
import os
import queue
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from scipy import ndimage

from . import ortho

SPARE = 0.4  # metres of cloud trained past the ground that is drawn
VOXEL = 0.025  # metres between the splat's starting points
SCALE = 0.75  # photo size the splat learns from, unless asked otherwise
SIZES = (("Full", 1.0), ("7/8", 0.875), ("3/4", 0.75), ("5/8", 0.625), ("1/2", 0.5),
         ("3/8", 0.375), ("1/4", 0.25))
STEPS = 15_000  # training steps, unless asked otherwise
LARGEST = 400.0  # square metres of ground trained at once
DENSITY = 4000  # most splats for each square metre
FEWEST, MOST = 100_000, 1_200_000  # and the limits on that (8 GB card)


def python() -> Path | None:
    """The splat environment's Python, if there is one."""
    named = os.environ.get("PHOTOGRAMMETRY_SPLAT")
    root = Path(__file__).resolve().parents[3]
    places = [Path(named)] if named is not None else [root / "tools" / "splat",
                                                     root / "compare" / "splat" / "env50",  # runs on RTX 50 too
                                                     root / "compare" / "splat" / "env"]
    return next((p / "python.exe" for p in places if (p / "python.exe").exists()), None)


def _points(las: Path, origin, unit: float, west: float, north: float, pixel: float,
            ground: np.ndarray):
    """(xyz in metres from the origin, rgb) of the cloud over the marked ground, thinned.

    ground: a mask with pixels of `pixel` metres, its top left corner at (west, north)."""
    kept, colours = [], []
    with laspy.open(las) as reader:
        for chunk in reader.chunk_iterator(2_000_000):
            p = (np.column_stack([chunk.x, chunk.y, chunk.z]) - origin) * unit
            column = np.floor((p[:, 0] - west) / pixel).astype(np.int64)
            row = np.floor((north - p[:, 1]) / pixel).astype(np.int64)
            keep = ((column >= 0) & (column < ground.shape[1])
                    & (row >= 0) & (row < ground.shape[0]))
            keep[keep] = ground[row[keep], column[keep]]
            colour = np.column_stack([chunk.red, chunk.green, chunk.blue])[keep]
            colour //= 257 if colour.max(initial=0) > 255 else 1
            p = p[keep].astype(np.float32)
            _, one = np.unique(np.floor(p / VOXEL).astype(np.int64), axis=0, return_index=True)
            kept.append(p[one])
            colours.append(colour[one].astype(np.uint8))
    xyz, rgb = np.concatenate(kept), np.concatenate(colours)
    _, one = np.unique(np.floor(xyz / VOXEL).astype(np.int64), axis=0, return_index=True)
    return xyz[one], rgb[one]


def _cut(camera, gain, falloff, xyz, sample, folder: Path, number: int, scale: float):
    """One photo's view of the strip: straightened, evened out, shrunk and masked."""
    path, _, R, C, lens = camera
    fx, fy, cx, cy = lens[:4]
    seen = (sample - C) @ R.T
    ok = seen[:, 2] > 0.1
    x, y = seen[ok, 0] / seen[ok, 2], seen[ok, 1] / seen[ok, 2]
    near = np.hypot(x, y) < 1.2
    with Image.open(path) as picture:
        width, height = picture.size
    u, v = ortho._lens(lens, x[near], y[near])
    on = (u > 0) & (u < width) & (v > 0) & (v < height)
    if on.sum() < max(0.05 * len(sample), 20):
        return None
    u, v = fx * x[near][on] + cx, fy * y[near][on] + cy  # in the straightened picture
    x0, y0 = max(int(u.min()) - 60, -200), max(int(v.min()) - 60, -200)
    x1, y1 = min(int(u.max()) + 60, width + 200), min(int(v.max()) + 60, height + 200)
    columns, rows = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    ux, uy = (columns + 0.5 - cx) / fx, (rows + 0.5 - cy) / fy
    du, dv = ortho._lens(lens, ux, uy)
    valid = (np.hypot(ux, uy) < 1.2) & (du > 1) & (du < width - 1) & (dv > 1) & (dv < height - 1)
    with Image.open(path) as picture:
        image = np.asarray(picture.convert("RGB"))
    u_, v_ = np.clip(du - 0.5, 0, width - 1.001), np.clip(dv - 0.5, 0, height - 1.001)
    a, b = u_.astype(np.int32), v_.astype(np.int32)
    s, t = (u_ - a)[..., None], (v_ - b)[..., None]
    found = ((image[b, a] * (1 - s) + image[b, a + 1] * s) * (1 - t)
             + (image[b + 1, a] * (1 - s) + image[b + 1, a + 1] * s) * t).astype(np.float32)
    centre = np.array([width, height]) / 2
    out = (((du - 0.5 - centre[0]) ** 2 + (dv - 0.5 - centre[1]) ** 2)
           / (centre @ centre))[..., None]
    found = ortho._ease(found * gain * np.exp(-(falloff[0] + falloff[1] * out) * out))
    found = np.clip(found + 0.5, 0, 255).astype(np.uint8)

    # the part of the cut-out that shows the strip
    w, h = x1 - x0, y1 - y0
    p = (xyz - C) @ R.T
    p = p[p[:, 2] > 0.1]
    u = ((fx * p[:, 0] / p[:, 2] + cx - x0) / 4).astype(int)
    v = ((fy * p[:, 1] / p[:, 2] + cy - y0) / 4).astype(int)
    small = np.zeros(((h + 3) // 4, (w + 3) // 4), bool)
    ok = (u >= 0) & (u < small.shape[1]) & (v >= 0) & (v < small.shape[0])
    small[v[ok], u[ok]] = True
    small = ndimage.binary_closing(ndimage.binary_dilation(small, iterations=3), iterations=3)
    mask = np.asarray(Image.fromarray(small).resize((w, h), Image.NEAREST))

    nw, nh = round(w * scale), round(h * scale)
    kx, ky = nw / w, nh / h
    image = np.asarray(Image.fromarray(found).resize((nw, nh), Image.LANCZOS))
    valid = np.asarray(Image.fromarray(valid & mask).resize((nw, nh), Image.NEAREST))
    name = f"{number:04d}.npz"
    np.savez(folder / "views" / name, image=image, valid=valid)
    return dict(file=name, width=nw, height=nh, fx=float(fx * kx), fy=float(fy * ky),
                cx=float((cx - x0) * kx), cy=float((cy - y0) * ky), R=R.tolist(), C=C.tolist())


def _train(program: Path, folder: Path, report) -> None:
    """Run splat_train on the folder. report(fraction) is called often; it stops the training
    by raising."""
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    # The app's own libraries must not be picked up in place of the splat environment's.
    app = str(Path(__file__).resolve().parents[3] / ".conda").lower()
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                  if not p.lower().startswith(app))
    env["PATH"] = os.pathsep.join([str(program.parent), str(program.parent / "Library" / "bin"),
                                   env["PATH"]])
    log = folder / "log.txt"
    with open(log, "w", encoding="utf-8", errors="replace") as errors:
        process = subprocess.Popen(
            [str(program), "-u", str(Path(__file__).with_name("splat_train.py")), str(folder)],
            stdout=subprocess.PIPE, stderr=errors, text=True, encoding="utf-8", errors="replace",
            env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines = queue.Queue()
        threading.Thread(target=lambda: [*map(lines.put, process.stdout), lines.put(None)],
                         daemon=True).start()
        latest = 0.0
        try:
            while True:
                try:
                    line = lines.get(timeout=1)
                except queue.Empty:
                    report(latest)  # so Cancel is noticed during long silent steps
                    continue
                if line is None:
                    break
                if line.startswith("@@ "):
                    latest = float(line[3:])
                    report(latest)
            process.wait()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if process.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-12:]
        raise RuntimeError("Splat Fill failed.\n\n" + "\n".join(tail))


def draw(cameras: list, las: Path, work_folder: Path, origin, unit: float, west: float,
         north: float, pixel: float, area: np.ndarray, progress, scale: float = SCALE,
         steps: int = STEPS) -> np.ndarray:
    """A splat of part of a map window, drawn straight down: (height, width, 3).

    west, north, pixel: the window in metres from the origin. area: the (height, width) mask of
    the pixels wanted; only the ground there (and SPARE past it) is trained. work_folder: the
    calibration's, for the photos' brightness. scale: the photo size learned from. Black where
    the splat has nothing.
    """
    program = python()
    if program is None:
        raise ValueError("Splat Fill needs the splat environment, which isn't installed.")
    height, width = area.shape
    spare = int(np.ceil(SPARE / pixel))
    ground = ndimage.distance_transform_edt(~np.pad(area, spare)) <= SPARE / pixel
    size = ground.sum() * pixel ** 2
    if size > LARGEST:
        raise ValueError("That area is too large for Splat Fill. Draw a smaller one.")
    progress(0.0, "Reading the dense cloud")
    points, colours = _points(las, origin, unit, west - spare * pixel, north + spare * pixel,
                              pixel, ground)
    if len(points) < 100:
        raise ValueError("The dense cloud has no points there.")

    progress(0.02, "Matching the photos' brightness")
    gains, falloff = ortho._light(work_folder, cameras, lambda *_: progress(0.02,
                                                              "Matching the photos' brightness"))
    work = work_folder.parent / "splatfill"
    shutil.rmtree(work, ignore_errors=True)
    (work / "views").mkdir(parents=True)
    try:
        progress(0.05, "Cutting out the photos")
        np.savez(work / "points.npz", xyz=points, rgb=colours)
        sample = points[:: max(len(points) // 20000, 1)].astype(float)
        with ThreadPoolExecutor(min(6, os.cpu_count() or 4)) as pool:
            views = []
            for i, view in enumerate(pool.map(
                    lambda j: _cut(cameras[j], gains[j], falloff, points, sample, work, j, scale),
                    range(len(cameras)))):
                if view:
                    views.append(view)
                progress(0.05 + 0.1 * (i + 1) / len(cameras), "Cutting out the photos")
        if len(views) < 3:
            raise ValueError("Fewer than 3 photos see that area.")
        cap = int(np.clip(DENSITY * size, FEWEST, MOST))
        with open(work / "scene.json", "w") as file:
            json.dump(dict(views=views, west=float(west), north=float(north), pixel=float(pixel),
                           width=width, height=height, cap=cap, steps=int(steps),
                           high=float(np.percentile(points[:, 2], 99.8))), file)
        _train(program, work, lambda f: progress(0.15 + 0.85 * f, "Training the splat"))
        with Image.open(work / "ortho.png") as made:
            return np.asarray(made.convert("RGB"), np.float32)
    finally:
        shutil.rmtree(work, ignore_errors=True)
