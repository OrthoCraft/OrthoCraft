"""Automatic intersection tie points.

Where two straight edges cross (paint lines, roof corners, curb returns) the
same spot can usually be found again in other photos. Once the cameras are
roughly known, each crossing is flattened onto the ground, compared with the
crossings other photos see in the same place, and the ones that match are tied.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from ..core import adjust as ba

DETECT_WIDTH = 2048  # photos are searched at about this width
TILE = 48  # one intersection at most per tile
PER_PHOTO = 500
PATCH = 15  # samples each way in the ground-aligned patch
MATCH = 0.78  # correlation needed to call two patches the same place
MOST = 5000  # intersection tie points added at most


def lines_crossing(gray: np.ndarray) -> list[tuple[float, float, float]]:
    """(x, y, strength) of places where two straight edges meet or cross."""
    smooth = ndimage.gaussian_filter(gray, 1.0)
    gx, gy = ndimage.sobel(smooth, 1), ndimage.sobel(smooth, 0)
    size = np.hypot(gx, gy)
    ahead = np.round((np.arctan2(gy, gx) % np.pi) / (np.pi / 4)).astype(int) % 4
    peak = np.zeros(size.shape, bool)
    for k, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        peak |= (ahead == k) & (size >= np.roll(size, (dy, dx), (0, 1))) \
            & (size > np.roll(size, (-dy, -dx), (0, 1)))
    edge = peak & (size > max(np.percentile(size, 82), 30.0))
    angles = np.arange(0, 180, 2) * np.pi / 180
    cos, sin = np.cos(angles), np.sin(angles)
    reach = int(TILE * 0.75) + 1
    found = []
    for top in range(2, gray.shape[0] - TILE - 2, TILE):
        for left in range(2, gray.shape[1] - TILE - 2, TILE):
            y, x = np.nonzero(edge[top:top + TILE, left:left + TILE])
            if len(x) < 40:
                continue
            normal = np.arctan2(gy[y + top, x + left], gx[y + top, x + left]) % np.pi
            u, v = x - TILE / 2, y - TILE / 2
            # Each edge pixel only votes for lines that run the way its edge does.
            turn = (np.round(np.degrees(normal) / 2).astype(int)[:, None] + np.arange(-3, 4)) % 90
            rho = np.round(u[:, None] * cos[turn] + v[:, None] * sin[turn]).astype(int) + reach
            votes = np.bincount((turn * (2 * reach + 1) + rho).ravel(),
                                minlength=90 * (2 * reach + 1)).reshape(90, -1)
            first = int(votes.argmax())
            a1 = first // votes.shape[1]
            apart = np.abs((np.arange(90) - a1 + 45) % 90 - 45)  # in 2 degree steps
            second = np.where((apart >= 18)[:, None], votes, 0)
            a2 = int(second.argmax()) // votes.shape[1]
            if votes.flat[first] < 12 or second.max() < 12:
                continue
            lines = []
            for index in (first, int(second.argmax())):
                a, r = divmod(index, votes.shape[1])
                on = (np.abs(u * cos[a] + v * sin[a] - (r - reach)) <= 1.5) \
                    & (np.abs((normal - angles[a] + np.pi / 2) % np.pi - np.pi / 2) < 0.2)
                if on.sum() < 9:
                    break
                points = np.column_stack([u[on], v[on]])
                centre = points.mean(0)
                direction = np.linalg.svd(points - centre, full_matrices=False)[2][1]
                lines.append((direction, float(direction @ centre), points))
            if len(lines) < 2 or a1 == a2:
                continue
            A = np.array([lines[0][0], lines[1][0]])
            if abs(np.linalg.det(A)) < 0.5:
                continue
            cross = np.linalg.solve(A, [lines[0][1], lines[1][1]])
            # Both edges have to reach the crossing, not just point towards it.
            if np.abs(cross).max() > TILE / 2 or any(
                    np.linalg.norm(line[2] - cross, axis=1).min() > 6 for line in lines):
                continue
            strength = float(min(votes.flat[first], second.max()))
            found.append((float(cross[0] + left + TILE / 2), float(cross[1] + top + TILE / 2),
                          strength))
    return sorted(found, key=lambda f: -f[2])[:PER_PHOTO]


class _Ground:
    """Heights taken from the tie points."""

    def __init__(self, X: np.ndarray):
        self.tree, self.z = cKDTree(X[:, :2]), X[:, 2]

    def height(self, xy: np.ndarray) -> np.ndarray:
        _, near = self.tree.query(xy, 8)
        return np.median(self.z[near], axis=1)

    def under(self, R, C, lens, xy: np.ndarray) -> np.ndarray:
        """Where the rays through pixels xy of one camera meet the ground."""
        ideal = ba.undistort(np.tile(lens, (len(xy), 1)), xy)
        rays = np.column_stack([ideal, np.ones(len(xy))]) @ R
        z = np.full(len(xy), np.median(self.z))
        for _ in range(4):
            t = (z - C[2]) / np.minimum(rays[:, 2], -1e-3)
            points = C + rays * t[:, None]
            z = self.height(points[:, :2])
        return np.column_stack([points[:, :2], z])


def _describe(gray, scale, R, C, lens, ground_points, step):
    """A patch around each point as if looking straight down, north up."""
    offsets = (np.arange(PATCH) - PATCH // 2) * step
    dx, dy = np.meshgrid(offsets, -offsets)
    grid = np.column_stack([dx.ravel(), dy.ravel(), np.zeros(dx.size)])
    world = (ground_points[:, None, :] + grid[None]).reshape(-1, 3)
    n = len(world)
    pixel, _ = ba.see(np.broadcast_to(R, (n, 3, 3)), np.broadcast_to(C, (n, 3)),
                      np.tile(lens, (n, 1)), world)
    value = ndimage.map_coordinates(gray, [pixel[:, 1] / scale - 0.5, pixel[:, 0] / scale - 0.5],
                                    order=1, mode="nearest").reshape(len(ground_points), -1)
    value = value - value.mean(1, keepdims=True)
    spread = np.linalg.norm(value, axis=1, keepdims=True)
    return np.where(spread > 40, value / np.maximum(spread, 1e-9), 0).astype(np.float32)


def detect(paths: list[str], block: ba.Block, cache, key: str, progress) -> dict:
    """Intersections and their patches for every photo, remembered on disk."""
    if cache.exists():
        with np.load(cache) as data:
            if str(data["key"]) == key:
                return {k: data[k] for k in ("camera", "xy", "patch")}
    ground = _Ground(block.X)
    cameras, pixels, patches = [], [], []
    for i, path in enumerate(paths):
        progress(i / len(paths), f"Finding intersections: {i + 1} of {len(paths)} photos")
        with Image.open(path) as im:
            width = im.width
            im.draft("L", (DETECT_WIDTH, DETECT_WIDTH * im.height // width))
            im = im.convert("L")
            if im.width > DETECT_WIDTH * 1.4:
                im = im.resize((DETECT_WIDTH, round(DETECT_WIDTH * im.height / im.width)))
            gray = np.asarray(im, np.float32)
        scale = width / gray.shape[1]
        found = lines_crossing(gray)
        if not found:
            continue
        xy = (np.array([[x, y] for x, y, _ in found]) + 0.5) * scale
        lens = block.lens[block.group[i]]
        spots = ground.under(block.R[i], block.C[i], lens, xy)
        height = np.median(block.C[:, 2]) - np.median(block.X[:, 2])
        step = 1.5 * scale * height / lens[0]  # metres between samples
        patch = _describe(gray, scale, block.R[i], block.C[i], lens, spots, step)
        usable = np.abs(patch).sum(1) > 0
        cameras.append(np.full(int(usable.sum()), i))
        pixels.append(xy[usable])
        patches.append(patch[usable])
    out = {"camera": np.concatenate(cameras) if cameras else np.zeros(0, int),
           "xy": np.concatenate(pixels) if pixels else np.zeros((0, 2)),
           "patch": np.concatenate(patches) if patches else np.zeros((0, PATCH * PATCH), np.float32)}
    np.savez_compressed(cache, key=key, **out)
    return out


def match(block: ba.Block, found: dict, pixel: float):
    """Tie intersections seen in three or more photos.

    Returns (points, tracks), each track being [(camera, x, y), ...].
    """
    camera, xy, patch = found["camera"], found["xy"], found["patch"]
    if not len(camera):
        return np.zeros((0, 3)), []
    ground = _Ground(block.X)
    world = np.zeros((len(camera), 3))
    for i in np.unique(camera):
        here = camera == i
        world[here] = ground.under(block.R[i], block.C[i], block.lens[block.group[i]], xy[here])
    height = np.median(block.C[:, 2]) - np.median(block.X[:, 2])
    radius = max(20 * height / block.lens[0, 0], 0.3)  # allows for rough heights
    tree = cKDTree(world[:, :2])
    used = np.zeros(len(camera), bool)
    points, tracks = [], []
    for seed in range(len(camera)):
        if used[seed]:
            continue
        near = np.array(tree.query_ball_point(world[seed, :2], radius))
        near = near[~used[near] & (camera[near] != camera[seed])]
        if len(near) < 2:
            continue
        score = patch[near] @ patch[seed]
        best = {}
        for j, s in zip(near[score > MATCH], score[score > MATCH]):
            if s > best.get(camera[j], (MATCH, 0))[0]:
                best[camera[j]] = (s, j)
        members = [seed] + [j for _, j in best.values()]
        while len(members) >= 3:
            cam = camera[members]
            hit = ba.triangulate(block.R[cam], block.C[cam], block.lens[block.group[cam]],
                                 xy[members], pixel)
            if hit is None:
                break
            point, miss = hit
            if miss.max() <= 2.5 * pixel:
                used[members] = True
                points.append(point)
                tracks.append([(int(camera[j]), float(xy[j, 0]), float(xy[j, 1])) for j in members])
                break
            del members[int(miss.argmax())]
        if len(tracks) >= MOST:
            break
    return np.array(points).reshape(-1, 3), tracks
