"""Move a finished job from the project's coordinates to local ones.

The local point file gives where each point should be; a click on the orthomosaic says where
it is now. From the pairs come a shift and, if asked, a rotation and a scale. Copies of the
orthomosaic, the dense cloud and the linework are written with them; the originals are not
touched. The copies record no coordinate system, since none describes them.
"""

from __future__ import annotations

import copy
import math
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import laspy
import numpy as np
from osgeo import gdal

from . import classes, densereport, dxf
from .project import Feature, Project

SETTING = "local_shift"  # in project.settings
PARTS = ("orthomosaic", "cloud", "linework")
CHUNK = 2_000_000


@dataclass(frozen=True)
class Shift:
    """local = scale * turned(project - here) + there, and height + up."""

    here: tuple[float, float]
    there: tuple[float, float]
    turn: float = 0.0  # radians, anticlockwise
    scale: float = 1.0
    up: float = 0.0

    @property
    def matrix(self) -> np.ndarray:
        c, s = math.cos(self.turn), math.sin(self.turn)
        return self.scale * np.array([[c, -s], [s, c]])

    def apply(self, e, n):
        m = self.matrix
        de, dn = np.asarray(e, float) - self.here[0], np.asarray(n, float) - self.here[1]
        return (m[0, 0] * de + m[0, 1] * dn + self.there[0],
                m[1, 0] * de + m[1, 1] * dn + self.there[1])

    @property
    def east(self) -> float:
        """How far the middle of the located points moves."""
        return self.there[0] - self.here[0]

    @property
    def north(self) -> float:
        return self.there[1] - self.here[1]


def solve(pairs, rotate: bool, scale: str = "off", factor: float = 1.0,
          heights: bool = True) -> Shift:
    """pairs: ((e, n, z) on the job, (e, n, z) in the local file); the job's z may be None.

    scale is "off", "fit" (from the points) or "typed" (factor). Rotation and a fitted scale
    need two located points.
    """
    if not pairs:
        raise ValueError("Locate at least one point.")
    now = np.array([p[:2] for p, _ in pairs], float)
    local = np.array([q[:2] for _, q in pairs], float)
    here, there = now.mean(0), local.mean(0)
    a, b = now - here, local - there
    spread = float((a ** 2).sum())
    turn, size = 0.0, factor if scale == "typed" else 1.0
    if len(pairs) > 1 and spread > 0:
        dot = float((a * b).sum())
        cross = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
        if rotate:
            turn = math.atan2(cross, dot)
        if scale == "fit":
            size = (dot * math.cos(turn) + cross * math.sin(turn)) / spread
    if not size > 0:
        raise ValueError("The scale isn't usable. Check which point was located where.")
    rise = [q[2] - p[2] for p, q in pairs if p[2] is not None]
    up = float(np.mean(rise)) if heights and rise else 0.0
    return Shift((float(here[0]), float(here[1])), (float(there[0]), float(there[1])),
                 turn, float(size), up)


def misses(shift: Shift, pairs) -> list[tuple[float, float | None]]:
    """(distance in plan, height difference or None) left at each pair."""
    out = []
    for p, q in pairs:
        e, n = shift.apply(p[0], p[1])
        out.append((math.hypot(q[0] - float(e), q[1] - float(n)),
                    None if p[2] is None else q[2] - (p[2] + shift.up)))
    return out


def angle_text(turn: float) -> str:
    seconds = round(abs(math.degrees(turn)) * 3600)
    d, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    way = "" if not seconds else " CCW" if turn > 0 else " CW"
    return f"{d}° {m:02d}' {s:02d}\"{way}"


# The copies -------------------------------------------------------------


def names(project: Project, folder: str | Path) -> dict[str, Path]:
    """Where each copy goes, for the ones there is something to copy."""
    folder, stem = Path(folder), f"{project.name} local"
    out = {}
    ortho = project.products.orthomosaic
    if ortho and Path(ortho).exists():
        out["orthomosaic"] = folder / f"{stem} orthomosaic.tif"
    if densereport.cloud_of(project) is not None:
        out["cloud"] = folder / f"{stem} dense cloud.las"
    if project.features:
        out["linework"] = folder / f"{stem} linework.dxf"
    return out


def save_orthomosaic(source: str | Path, path: Path, shift: Shift, progress) -> None:
    """A north-up copy. Without rotation the pixels are kept exactly as they are."""
    gdal.UseExceptions()
    data = gdal.Open(str(source))
    west, dx, _, north, _, dy = data.GetGeoTransform()
    corner_e, corner_n = (float(v) for v in shift.apply(west, north))
    part = path.with_name(path.stem + ".part.tif")  # never leave a half-written file
    try:
        if not shift.turn:
            data = None
            progress(0.0, "Copying the orthomosaic")
            shutil.copyfile(source, part)
            out = gdal.OpenEx(str(part), gdal.OF_UPDATE | gdal.OF_RASTER,
                              open_options=["IGNORE_COG_LAYOUT_BREAK=YES"])
            out.SetGeoTransform((corner_e, dx * shift.scale, 0, corner_n, 0, dy * shift.scale))
            out.SetProjection("")
            out = None
        else:
            m = shift.matrix
            turned = gdal.GetDriverByName("VRT").CreateCopy("", data)
            turned.SetProjection("")
            turned.SetGeoTransform((corner_e, m[0, 0] * dx, m[0, 1] * dy,
                                    corner_n, m[1, 0] * dx, m[1, 1] * dy))

            def report(fraction, *_):
                progress(0.9 * fraction, "Rotating the orthomosaic")
                return 1

            out = gdal.Warp(str(part), turned, xRes=dx * shift.scale, yRes=-dy * shift.scale,
                            resampleAlg="bilinear", multithread=True, warpMemoryLimit=512,
                            dstAlpha=data.RasterCount == 3, callback=report,
                            creationOptions=["TILED=YES", "COMPRESS=DEFLATE",
                                             "BIGTIFF=IF_SAFER", "NUM_THREADS=ALL_CPUS"])
            progress(0.92, "Building the zoomed-out levels")
            out.BuildOverviews("AVERAGE", [2, 4, 8, 16, 32])
            out = turned = data = None
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    made = gdal.Open(str(path)).GetGeoTransform()
    path.with_suffix(".tfw").write_text(  # for CAD programs that read a world file
        "".join(f"{v:.10f}\n" for v in (made[1], made[4], made[2], made[5],
                                        made[0] + made[1] / 2, made[3] + made[5] / 2)))


def save_cloud(source: str | Path, path: Path, shift: Shift, labels, progress) -> None:
    """The dense cloud moved, with its classes written in if it has been classified."""
    part = path.with_name(path.stem + ".part.las")
    try:
        with laspy.open(source) as reader:
            header = copy.deepcopy(reader.header)
            header.vlrs = type(header.vlrs)(v for v in header.vlrs
                                            if v.user_id != "LASF_Projection")
            middle = (header.mins + header.maxs) / 2
            e, n = shift.apply(middle[0], middle[1])
            header.offsets = np.floor([float(e), float(n), middle[2] + shift.up])
            done = 0
            with laspy.open(part, mode="w", header=header) as writer:
                for chunk in reader.chunk_iterator(CHUNK):
                    record = laspy.ScaleAwarePointRecord(
                        chunk.array.copy(), header.point_format, header.scales, header.offsets)
                    record.x, record.y = shift.apply(chunk.x, chunk.y)
                    record.z = np.asarray(chunk.z) + shift.up
                    if labels is not None:
                        record.classification = labels[done:done + len(chunk)]
                    writer.write_points(record)
                    done += len(chunk)
                    progress(done / max(header.point_count, reader.header.point_count, 1),
                             "Moving the dense cloud")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def moved(feature: Feature, shift: Shift) -> Feature:
    def point(v):
        e, n = shift.apply(v[0], v[1])
        return [float(e), float(n), None if v[2] is None else v[2] + shift.up]

    return replace(feature, vertices=[point(v) for v in feature.vertices],
                   segments=[point(k) if isinstance(k, list) else k for k in feature.segments])


def save_linework(project: Project, path: Path, shift: Shift) -> None:
    dxf.export_dxf(replace(project, features=[moved(f, shift) for f in project.features]), path)


def report_text(project: Project, shift: Shift, rows) -> str:
    """rows: (name, distance off, height off) for the located points."""
    unit, d = project.crs.unit, project.crs.decimals + 1
    lines = [f"{project.name}: project coordinates ({project.crs.name}) to local, in {unit}",
             "",
             f"Point in project  E {shift.here[0]:.{d}f}  N {shift.here[1]:.{d}f}",
             f"Same point, local E {shift.there[0]:.{d}f}  N {shift.there[1]:.{d}f}",
             f"Rotation          {angle_text(shift.turn)}",
             f"Scale             {shift.scale:.8f}",
             f"Up                {shift.up:+.{d}f}",
             "",
             "Rotation and scale are about the point above.",
             "",
             "Point, off in plan, off in height"]
    lines += [f"{name}, {plan:.{d}f}, " + ("no height" if up is None else f"{up:+.{d}f}")
              for name, plan, up in rows]
    return "\n".join(lines) + "\n"


def save(project: Project, targets: dict[str, Path], shift: Shift, rows,
         progress=lambda f, message: None, picture=None) -> list[Path]:
    """Write the copies named in targets (see names) and a note of the shift used.

    picture is (options, area, polygon) from the GeoTIFF export window, in local coordinates."""
    sources = [Path(p).resolve() for p in (project.products.orthomosaic,
                                           densereport.cloud_of(project)) if p]
    if any(path.resolve() in sources for path in targets.values()):
        raise ValueError("That would overwrite the original. Pick another folder.")
    share = 1 / max(len(targets), 1)
    written = []
    for i, (part, path) in enumerate(targets.items()):
        def step(f, message, start=i * share):
            progress(start + f * share, message)

        if part == "orthomosaic" and picture is not None:
            from . import tiffexport  # it uses this module too

            options, area, polygon = picture
            written += tiffexport.export(project, project.products.orthomosaic, path, options,
                                         area, polygon, step, shift)
            continue
        if part == "orthomosaic":
            save_orthomosaic(project.products.orthomosaic, path, shift, step)
        elif part == "cloud":
            found = classes.load(project)
            save_cloud(densereport.cloud_of(project), path, shift,
                       None if found is None else found[0], step)
        else:
            step(0.0, "Moving the linework")
            save_linework(project, path, shift)
        written.append(path)
    if written:
        note = written[0].parent / f"{project.name} local shift.txt"
        note.write_text(report_text(project, shift, rows), encoding="utf-8")
        written.append(note)
    return written
