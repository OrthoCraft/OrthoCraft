"""OpenMVS (CUDA) depth and fusion, one block of ground at a time.

Fusing a whole site at once needs more memory than a desktop has (over 100 GB for 200
photos), so larger sites are cut into blocks of ground. Each block is densified from the
photos that see it, keeps only its own ground, and the points are joined afterwards.
(OpenMVS's own --sub-scene-area split crashes unless depth maps already exist.)
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from array import array
from pathlib import Path

import numpy as np

# 2.4.0's CUDA code does not load on RTX 30 cards, so the version is fixed.
FOLDER = "openmvs-2.3.0"
BLOCK_PHOTOS = 125  # the most photos fused together: 124 fit in 32 GB, 202 did not
SEEN = 50  # tie points a photo must have in a block to be used for it
SHARE = 0.1  # and at least this share of all its tie points
MARGIN = 5.0  # metres of surroundings whose photos a block also gets
SMALLEST = 20.0  # metres: a block is not cut narrower than this
FINE_SMALLEST = 8.0  # the same for full size patches
NEIGHBOURS = 5  # photos each depth map is matched against
DEPTH_THREADS = 4  # while depth maps are checked against each other

# OpenMVS sends no progress through a pipe, only to the log file in its working folder.
# Shares of one block, measured on a 124 photo site. Joining the depth maps is the longest
# part and logs nothing until it is done.
_DEPTH, _CHECKED, _FILTERED = 0.17, 0.30, 0.38
_IMAGES = re.compile(r"Preparing images for dense reconstruction completed: (\d+) images")


def folder() -> Path | None:
    """Where the OpenMVS programs are, if they have been put in the tools folder."""
    named = os.environ.get("PHOTOGRAMMETRY_OPENMVS")
    root = (Path(named) if named is not None
            else Path(__file__).resolve().parents[3] / "tools" / FOLDER)
    found = sorted(root.rglob("DensifyPointCloud.exe")) if root.is_dir() else []
    return found[0].parent if found else None


def plan_blocks(ties: np.ndarray, cam: np.ndarray, point: np.ndarray, centres: np.ndarray,
                limit: int = BLOCK_PHOTOS, only: np.ndarray | None = None,
                smallest: float = SMALLEST) -> list[tuple[tuple, np.ndarray]]:
    """Cut the site into (ground rectangle, photo numbers) with at most limit photos each.

    ties: (n, 2) ground positions of tie points; cam, point: which photo saw which of them;
    centres: (m, 2) camera positions. The rectangles (west, east, south, north) tile the
    whole plane, so every dense point belongs to exactly one."""
    low, high = ties.min(0), ties.max(0)
    done, todo = [], [((-np.inf, np.inf, -np.inf, np.inf), np.arange(len(ties)))]
    while todo:
        rect, inside = todo.pop()
        west, east, south, north = rect
        near = ((ties[:, 0] >= west - MARGIN) & (ties[:, 0] < east + MARGIN)
                & (ties[:, 1] >= south - MARGIN) & (ties[:, 1] < north + MARGIN))
        counts = np.bincount(cam[near[point]], minlength=len(centres))
        total = np.bincount(cam, minlength=len(centres))
        over = ((centres[:, 0] >= west) & (centres[:, 0] < east)
                & (centres[:, 1] >= south) & (centres[:, 1] < north))
        if only is not None:  # photos that see none of the area stay out
            over &= only
        photos = np.flatnonzero((counts >= np.maximum(SEEN, SHARE * total)) | over)
        size = np.minimum((east, north), high) - np.maximum((west, south), low)
        axis = int(size[1] > size[0])
        if len(photos) > limit and size[axis] >= 2 * smallest and len(inside) > 1:
            cut = float(np.median(ties[inside, axis]))
            first = ties[inside, axis] < cut
            for side, mine in ((1, inside[first]), (0, inside[~first])):
                half = list(rect)
                half[2 * axis + side] = cut
                todo.append((tuple(half), mine))
        elif len(inside):
            # A full size patch that can't be cut narrower keeps the photos that see most of it.
            if smallest < SMALLEST and len(photos) > limit:
                photos = np.sort(photos[np.argsort(-counts[photos], kind="stable")][:limit])
            done.append((rect, photos))
    return done


def make_scene(programs: Path, stereo: Path, progress, at: float, title: str) -> None:
    """An OpenMVS scene from COLMAP's undistorted workspace in stereo.

    Its view numbers are the photos' places in the workspace's list, counted from 0."""
    _run(programs / "InterfaceCOLMAP.exe",
         ["-i", stereo, "-o", stereo / "scene.mvs", "--image-folder", "images/"],
         stereo, progress, at, at, title)


def _densify(programs: Path, stereo: Path, options, longest: int, progress, start: float,
             end: float, title: str, passes: int, geometric: int, depth_only: bool) -> None:
    sources = NEIGHBOURS if options.min_matches <= 4 else NEIGHBOURS + 3
    masks = stereo / "masks"  # if there, only the marked part of each photo is measured
    only = ["--mask-path", f"{masks}{os.sep}", "--ignore-mask-label", 0] if masks.is_dir() else []
    _run(programs / "DensifyPointCloud.exe",
         ["-i", "scene.mvs", "-o", "dense.mvs",
          "--resolution-level", 0, "--max-resolution", longest,
          "--number-views", sources, "--number-views-fuse", options.min_matches,
          "--geometric-iters", geometric, "--fusion-mode", int(depth_only),
          "--estimate-roi", 0, "--estimate-normals", 0, "--estimate-colors", 1,
          # Each thread of the depth check holds its own photos and maps: 16 filled 31 GB
          # of RAM, 4 peak at 20 GB and take about as long.
          *(["--max-threads", DEPTH_THREADS] if geometric else []), *only],
         stereo, progress, start, end, title, passes)


def measure(programs: Path, stereo: Path, options, longest: int, progress, start: float,
            end: float, title: str) -> None:
    """Depth maps alone, left in stereo as depthNNNN.dmap."""
    _densify(programs, stereo, options, longest, progress, start, end, title,
             3 if options.cross_check else 1, 2 if options.cross_check else 0, True)


def densify(programs: Path, stereo: Path, sink, options, longest: int, point: np.dtype,
            rect: tuple, progress, start: float, end: float, title: str,
            measured: bool = False) -> int:
    """Depth and fusion for a scene; measured: its depth maps are already there.

    Appends the points over rect to sink as `point` records (metres from the origin)."""
    checked = options.cross_check and not measured
    _densify(programs, stereo, options, longest, progress, start, end, title,
             3 if checked else 1, 2 if checked else 0, False)
    made = stereo / "dense.ply"
    return append_points(made, sink, point, rect) if made.exists() else 0


def log_progress(text: str, passes: int) -> tuple[float, str]:
    """How far DensifyPointCloud has got, from its log: (share of the block, what it does)."""
    found = _IMAGES.search(text)
    if not found or not int(found[1]):
        return 0.0, ""
    photos = int(found[1])
    if "Depth-maps fused" in text:
        return 0.97, "saving points"
    filtered = len(re.findall(r"Depth map +\d+ filtered using", text))
    if filtered >= photos:
        return _FILTERED, "joining the depth maps"
    if filtered:
        return _CHECKED + (_FILTERED - _CHECKED) * filtered / photos, "filtering depth"
    depths = len(re.findall(r"Depth-map for image +\d+ estimated", text))
    if depths > photos and passes > 1:
        share = min((depths - photos) / (photos * (passes - 1)), 1.0)
        return _DEPTH + (_CHECKED - _DEPTH) * share, "cross-checking depth"
    return (_DEPTH if passes > 1 else _CHECKED) * min(depths / photos, 1.0), "measuring depth"


def _run(program: Path, arguments: list, work: Path, progress, start: float, end: float,
         title: str, passes: int = 0) -> str:
    """One OpenMVS command, returning what it printed. Stops it if progress raises.

    With passes (depth passes over the photos), progress follows the command's log."""
    logs = f"{program.stem}-*.log"
    old = set(work.glob(logs))
    printed = work / f"{program.stem}.out"
    began = time.monotonic()
    joining = None  # when joining the depth maps began
    with open(printed, "w", encoding="utf-8") as out:
        process = subprocess.Popen(
            [str(program), "-w", str(work), *map(str, arguments)], cwd=work, stdout=out,
            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            progress(start, title)
            while True:
                try:
                    process.wait(1.0)
                    break
                except subprocess.TimeoutExpired:
                    pass
                new = sorted(set(work.glob(logs)) - old) if passes else []
                share, doing = (log_progress(new[-1].read_text("utf-8", "replace"), passes)
                                if new else (0.0, ""))
                if doing == "joining the depth maps":
                    now = time.monotonic()
                    joining = joining or now
                    # No count to go by: creep on, about as long again as the parts before.
                    before = max(joining - began, 30.0)
                    share += (0.95 - share) * (1 - math.exp(-(now - joining) / before))
                    doing += f", {int((now - joining) // 60)} min so far"
                progress(start + (end - start) * share, f"{title}: {doing}" if doing else title)
        except BaseException:
            process.kill()
            raise
        finally:
            process.wait()
    text = printed.read_text("utf-8", "replace")
    if process.returncode:
        sys.stderr.write("".join(text.splitlines(keepends=True)[-30:]))
        if "out of memory" in text.lower() or "bad_alloc" in text.lower():
            raise MemoryError("Out of memory: try a smaller Image Scale.")
        raise RuntimeError(f"{title} failed (code {process.returncode & 0xFFFFFFFF:#x}).")
    return text


def append_points(ply: Path, sink, point: np.dtype, rect: tuple | None = None) -> int:
    """Append an OpenMVS cloud's positions and colours to sink as `point` records.

    Each point also carries lists of the photos it came from, so its length varies.
    rect (west, east, south, north) keeps only the points over that ground. Returns how
    many were written."""
    with open(ply, "rb") as f:
        count = 0
        for line in iter(f.readline, b""):
            if line.startswith(b"element vertex"):
                count = int(line.split()[-1])
            if line.strip() == b"end_header":
                break
        left, rest, written = count, b"", 0
        while left:
            block = f.read(1 << 26)
            buf = rest + block
            end, p, starts = len(buf), 0, array("q")
            add = starts.append
            # x y z (12), colour (3), then two counted lists of 4-byte values.
            while left and p + 16 <= end:
                q = p + 16 + 4 * buf[p + 15]
                if q >= end:
                    break
                q += 1 + 4 * buf[q]
                if q > end:
                    break
                add(p)
                p, left = q, left - 1
            if left and not block:
                raise RuntimeError("The dense point file is cut short.")
            raw = np.frombuffer(buf, np.uint8)
            at = np.frombuffer(starts, np.int64)
            points = np.zeros(len(at), point)
            points["xyz"] = raw[at[:, None] + np.arange(12)].view("<f4").reshape(-1, 3)
            points["rgb"] = raw[at[:, None] + np.arange(12, 15)]
            if rect:
                x, y = points["xyz"][:, 0], points["xyz"][:, 1]
                points = points[(x >= rect[0]) & (x < rect[1]) & (y >= rect[2]) & (y < rect[3])]
            sink.write(points.tobytes())
            written += len(points)
            rest = buf[p:]
    return written
