"""Builds a small simulated site so every view can be tried before the pipeline exists.

Nothing here is survey data. Results are flagged `simulated`, which puts a
banner on the report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from . import crs as crs_mod
from .model3d import offset_path
from .project import (PROJECT_SUFFIX, ROLE_CHECK, ROLE_CONTROL, UNITS, CameraResult, Feature, GroundPoint, Layer, Photo,
                      PointResult, Products, Project, Results)
from .raster import write_geotiff

EPSG = 2227  # NAD83 / California zone 3 (ftUS)
WEST, SOUTH = 6_120_000.0, 2_110_000.0
WIDTH, HEIGHT = 800, 600  # feet
ORTHO_CELL = 0.25
FLIGHT_HEIGHT = 200.0
IMAGE_PX = (1200, 900)
FOOTPRINT = (300.0, 225.0)  # feet on the ground


def build(folder: str | Path) -> Path:
    """Write the sample files into folder and return the project file."""
    folder = Path(folder)
    (folder / "photos").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    north = SOUTH + HEIGHT

    ground, surface = _terrain(1.0, rng)
    ortho = _paint(ORTHO_CELL, rng)
    products = Products(*(str(folder / n) for n in (
        "orthomosaic.tif", "dsm.tif", "sparse_dsm.tif", "overlap.tif", "cloud.las", "mesh.ply")))
    write_geotiff(products.orthomosaic, ortho, WEST, north, ORTHO_CELL, EPSG)
    write_geotiff(products.dsm, surface.astype(np.float32), WEST, north, 1.0, EPSG, -9999)
    sparse = gaussian_filter(surface, 5)[::8, ::8] + rng.normal(0, 0.25, surface[::8, ::8].shape)
    write_geotiff(products.sparse_dsm, sparse.astype(np.float32), WEST, north, 8.0, EPSG, -9999)
    _write_cloud(products.point_cloud, surface, ortho, rng)
    _write_mesh(products.mesh, surface, ortho)

    def height(e, n, grid=surface):
        row, col = (north - np.asarray(n)) - 0.5, (np.asarray(e) - WEST) - 0.5
        return map_coordinates(grid, [np.atleast_1d(row), np.atleast_1d(col)], order=1, mode="nearest")

    project = Project(name="Sample site", crs=crs_mod.projected(EPSG), products=products)

    targets = [("CP-1", 60, 60, ROLE_CONTROL), ("CP-2", 740, 70, ROLE_CONTROL),
               ("CP-3", 735, 540, ROLE_CONTROL), ("CP-4", 65, 545, ROLE_CONTROL),
               ("CP-5", 400, 215, ROLE_CONTROL), ("CK-1", 250, 480, ROLE_CHECK),
               ("CK-2", 600, 215, ROLE_CHECK), ("CK-3", 180, 215, ROLE_CHECK)]
    for name, x, y, role in targets:
        e, n = WEST + x, SOUTH + y
        project.points.append(GroundPoint(name, e, n, round(float(height(e, n)[0]), 3), role,
                                          0.03, 0.05, "Aerial target"))

    overlap = np.zeros((HEIGHT // 2, WIDTH // 2), np.float32)
    results = Results(simulated=True, reprojection_px=0.61, tie_points=48213, gsd=ORTHO_CELL,
                      area=float(WIDTH * HEIGHT), focal_initial_px=3666.7, focal_optimized_px=3658.2)
    unit_m = UNITS[project.crs.unit]
    index = 0
    for line, y in enumerate(np.linspace(80, HEIGHT - 80, 5)):
        xs = np.linspace(100, WIDTH - 100, 8)
        for x in xs if line % 2 == 0 else xs[::-1]:
            index += 1
            true = np.array([WEST + x, SOUTH + y, float(ground.mean()) + FLIGHT_HEIGHT])
            true += rng.normal(0, 1.5, 3)
            initial = true + rng.normal(0, (0.08, 0.08, 0.14))
            computed = true + rng.normal(0, 0.015, 3)
            path = folder / "photos" / f"SAMPLE_{index:04d}.jpg"
            lon, lat = crs_mod.to_lonlat(project.crs, initial[0], initial[1])
            _write_photo(path, ortho, true, lat, lon, initial[2] * unit_m)
            project.photos.append(Photo(
                str(path), lat, lon, initial[2] * unit_m, 90.0 if line % 2 == 0 else -90.0, -90.0,
                0.0, "", "Simulated camera", *IMAGE_PX, None, 0.1 * unit_m, 0.15 * unit_m))
            calibrated = index != 40
            results.cameras.append(CameraResult(
                path.name, calibrated, initial.tolist(), computed.tolist() if calibrated else None,
                [*rng.normal(0, 0.8, 2), 0.0], np.abs(rng.normal(0.02, 0.004, 3)).tolist(),
                np.abs(rng.normal(0.004, 0.001, 3)).tolist(), 0.1, 0.15))
            if calibrated:
                c0, r0 = (true[0] - WEST - FOOTPRINT[0] / 2) / 2, (north - true[1] - FOOTPRINT[1] / 2) / 2
                overlap[max(0, int(r0)):int(r0 + FOOTPRINT[1] / 2),
                        max(0, int(c0)):int(c0 + FOOTPRINT[0] / 2)] += 1
    write_geotiff(products.overlap, overlap, WEST, north, 2.0, EPSG)

    for p in project.points:
        s = (0.03, 0.03, 0.05) if p.role == ROLE_CONTROL else (0.06, 0.06, 0.12)
        results.points[p.name] = PointResult((np.array([p.e, p.n, p.z]) + rng.normal(0, s)).tolist(),
                                             int(rng.integers(5, 12)), float(rng.uniform(0.3, 0.8)))
    project.results = results

    def line(layer, kind, xy):
        e, n = WEST + np.array([p[0] for p in xy], float), SOUTH + np.array([p[1] for p in xy], float)
        project.features.append(Feature(layer, kind, np.column_stack([e, n, height(e, n)]).tolist()))

    project.layers += [Layer("EDGE-PAVEMENT", "#ffd400"), Layer("BUILDING", "#ff4fa3")]
    line("EDGE-PAVEMENT", "line", [(x, 280) for x in range(5, 800, 79)])
    line("EDGE-PAVEMENT", "line", [(x, 320) for x in range(5, 800, 79)])
    line("BUILDING", "polygon", [(300, 390), (430, 390), (430, 470), (300, 470)])

    out = folder / f"sample{PROJECT_SUFFIX}"
    project.save(out)
    return out


def _grid(cell: float):
    """Site coordinates in feet at each cell centre, row 0 at the north edge."""
    x = (np.arange(int(WIDTH / cell)) + 0.5) * cell
    y = HEIGHT - (np.arange(int(HEIGHT / cell)) + 0.5) * cell
    return np.meshgrid(x, y)


def _masks(x, y):
    road = np.abs(y - 300) < 20
    curb = (np.abs(y - 300) >= 20) & (np.abs(y - 300) < 21)
    building = (x > 300) & (x < 430) & (y > 390) & (y < 470)
    lot = (x > 260) & (x < 560) & (y > 340) & (y < 385)
    return road, curb, building, lot


def _terrain(cell, rng):
    x, y = _grid(cell)
    ground = 120 + 14 * np.sin(x / 210) * np.cos(y / 170) + 0.02 * x
    ground += gaussian_filter(rng.normal(0, 1, x.shape), 12) * 8
    road, curb, building, lot = _masks(x, y)
    level = 121 + 0.02 * x
    blend = np.clip(1 - (np.abs(y - 300) - 24) / 45, 0, 1)
    ground = ground * (1 - blend) + level * blend
    ground = np.where(curb, ground + 0.5, ground)
    surface = np.where(building, 150.0, ground)
    for tx, ty, r in _trees():
        d = np.hypot(x - tx, y - ty)
        surface = np.where(d < r, np.maximum(surface, ground + 24 * np.sqrt(np.clip(1 - (d / r) ** 2, 0, 1))), surface)
    return ground, surface


def _trees():
    rng = np.random.default_rng(3)
    spots = []
    while len(spots) < 45:
        x, y, r = rng.uniform(20, 780), rng.uniform(20, 580), rng.uniform(8, 16)
        if abs(y - 300) > 60 and not (220 < x < 600 and 320 < y < 510) and all(
                np.hypot(x - a, y - b) > 40 for a, b in
                ((60, 60), (740, 70), (735, 540), (65, 545), (400, 215), (600, 215), (180, 215))):
            spots.append((x, y, r))
    return spots


def _paint(cell, rng):
    x, y = _grid(cell)
    noise = gaussian_filter(rng.normal(0, 1, x.shape).astype(np.float32), 2) * 5
    patches = gaussian_filter(rng.normal(0, 1, x.shape).astype(np.float32), 40)
    patches /= np.abs(patches).max()
    img = np.empty(x.shape + (3,), np.float32)
    img[:] = (122, 128, 84)
    img += patches[..., None] * np.array([28, 14, 14])
    road, curb, building, lot = _masks(x, y)
    img[lot] = (98, 98, 100)
    img[lot & (np.abs((x - 270) % 20) < 0.5)] = (225, 225, 220)
    img[road] = (78, 79, 82)
    img[(np.abs(y - 300) < 0.5) & (x % 40 < 22)] = (232, 196, 60)
    img[curb] = (190, 188, 180)
    img[building] = (172, 168, 162)
    img[building & (np.abs(y - 430) < 1.2)] = (120, 116, 112)
    img += noise[..., None] * 6
    for tx, ty, r in _trees():
        d = np.hypot(x - tx, y - ty)
        m = d < r
        shade = 1 - 0.35 * (d[m] / r)[:, None] + noise[m][:, None] * 0.05
        img[m] = np.array([62, 92, 44]) * shade
    # Black and white aerial targets, 4 ft across.
    for tx, ty in ((60, 60), (740, 70), (735, 540), (65, 545), (400, 215), (250, 480),
                   (600, 215), (180, 215)):
        m = (np.abs(x - tx) < 2) & (np.abs(y - ty) < 2)
        img[m] = np.where(((x[m] > tx) == (y[m] > ty))[:, None], 245, 15)
    return img.clip(0, 255).astype(np.uint8)


def _write_cloud(path, surface, ortho, rng, count=600_000):
    import laspy

    x, y = rng.uniform(0.5, WIDTH - 0.5, count), rng.uniform(0.5, HEIGHT - 0.5, count)
    z = map_coordinates(surface, [HEIGHT - y - 0.5, x - 0.5], order=1, mode="nearest")
    color = ortho[((HEIGHT - y) / ORTHO_CELL).astype(int), (x / ORTHO_CELL).astype(int)]
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.offsets, header.scales = [WEST, SOUTH, 0], [0.001] * 3
    las = laspy.LasData(header)
    las.x, las.y, las.z = WEST + x, SOUTH + y, z + rng.normal(0, 0.04, count)
    las.red, las.green, las.blue = (color[:, i].astype(np.uint16) * 257 for i in range(3))
    las.write(path)


def _write_mesh(path, surface, ortho):
    import pyvista as pv

    x, y = _grid(1.0)
    faces = pv.StructuredGrid(x, y, surface).extract_surface(algorithm="dataset_surface").triangulate()
    pts = np.asarray(faces.points)
    rows = np.clip((HEIGHT - pts[:, 1]) / ORTHO_CELL, 0, ortho.shape[0] - 1).astype(int)
    cols = np.clip(pts[:, 0] / ORTHO_CELL, 0, ortho.shape[1] - 1).astype(int)
    faces.save(path, texture=ortho[rows, cols])
    offset_path(path).write_text(f"{WEST} {SOUTH} 0\n")


def _write_photo(path, ortho, position, lat, lon, alt_m):
    cx, cy = (position[0] - WEST) / ORTHO_CELL, (SOUTH + HEIGHT - position[1]) / ORTHO_CELL
    w, h = FOOTPRINT[0] / ORTHO_CELL, FOOTPRINT[1] / ORTHO_CELL
    box = tuple(int(v) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    im = Image.fromarray(ortho).crop(box).resize(IMAGE_PX, Image.Resampling.BICUBIC)
    exif = Image.Exif()
    exif[0x0110] = "Simulated camera"

    def dms(v):
        v = abs(v)
        m = v % 1 * 60
        return int(v), int(m), m % 1 * 60

    exif.get_ifd(0x8825).update({1: "N" if lat >= 0 else "S", 2: dms(lat), 3: "E" if lon >= 0 else "W",
                                 4: dms(lon), 5: b"\0", 6: alt_m})
    im.save(path, quality=88, exif=exif)
