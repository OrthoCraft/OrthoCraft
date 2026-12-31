"""Bundle adjustment with camera positions and control points.

Ties every photo together at once: tie point and mark pixels, GPS positions
(which may all be shifted by the same unknown amount) and surveyed control.
Distances are in metres. A camera sees a world point X at R @ (X - C), with x
right, y down and z forward, through the OpenCV lens model
(fx, fy, cx, cy, k1, k2, p1, p2, k3). Eight values mean k3 is zero.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

HUBER = 2.0  # residuals beyond this many sigmas are down-weighted
TURN_SIGMA = np.radians(3.0)  # how far a recorded camera angle is trusted
BATCH = 256  # points multiplied together when they are eliminated
STRIPS = 12  # the site is cut into this many to put neighbouring points together
THREADS = 4


@dataclass
class Block:
    """Everything being adjusted, and the measurements holding it."""

    R: np.ndarray  # (cameras, 3, 3)
    C: np.ndarray  # (cameras, 3)
    group: np.ndarray  # which lens each camera uses
    lens: np.ndarray  # (lenses, 8)
    X: np.ndarray  # (points, 3)
    obs_cam: np.ndarray
    obs_point: np.ndarray
    obs_xy: np.ndarray  # (observations, 2) pixels
    obs_sigma: np.ndarray  # pixels
    tags: np.ndarray  # (cameras, 3) GPS positions, nan where unknown
    tag_sigma: np.ndarray  # (cameras, 3)
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))  # tag = C + shift
    shift_sigma: np.ndarray | None = None  # None holds the shift fixed
    held_point: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # control
    held_xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    held_sigma: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    lens_free: np.ndarray = field(default_factory=lambda: np.ones(9, bool))
    lens_trust: float = 1.0  # smaller holds the lens closer to where it started
    turns: np.ndarray | None = None  # (cameras, 3, 3) recorded rotations, nan where unknown
    # (lenses,) focal length in pixels known beforehand, nan where not; and how far it may be out
    known_focal: np.ndarray | None = None
    known_sigma: float = 0.001  # share of the focal length

    def __post_init__(self):
        if self.lens.shape[1] == 8:
            self.lens = np.column_stack([self.lens, np.zeros(len(self.lens))])
        if len(self.lens_free) == 8:
            self.lens_free = np.append(self.lens_free, False)


def see(R, C, lens, X):
    """Pixels of points X in cameras (R, C); all arrays are per observation."""
    Xc = np.einsum("nij,nj->ni", R, X - C)
    z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
    x, y = Xc[:, 0] / z, Xc[:, 1] / z
    fx, fy, cx, cy, k1, k2, p1, p2 = lens.T[:8]
    k3 = lens[:, 8] if lens.shape[1] > 8 else 0.0
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.column_stack([fx * xd + cx, fy * yd + cy]), (Xc, x, y, r2, radial, xd, yd)


def _jacobians(block: Block):
    cam, point = block.obs_cam, block.obs_point
    R, lens = block.R[cam], block.lens[block.group[cam]]
    uv, (Xc, x, y, r2, radial, xd, yd) = see(R, block.C[cam], lens, block.X[point])
    fx, fy, _, _, k1, k2, p1, p2, k3 = lens.T
    n = len(cam)
    dr = 2 * (k1 + 2 * k2 * r2 + 3 * k3 * r2 * r2)  # d radial / d(x, y) is dr * (x, y)

    duv_dxy = np.empty((n, 2, 2))
    duv_dxy[:, 0, 0] = fx * (radial + x * x * dr + 2 * p1 * y + 6 * p2 * x)
    duv_dxy[:, 0, 1] = fx * (x * y * dr + 2 * p1 * x + 2 * p2 * y)
    duv_dxy[:, 1, 0] = fy * (x * y * dr + 2 * p1 * x + 2 * p2 * y)
    duv_dxy[:, 1, 1] = fy * (radial + y * y * dr + 6 * p1 * y + 2 * p2 * x)
    z = Xc[:, 2]
    dxy_dXc = np.zeros((n, 2, 3))
    dxy_dXc[:, 0, 0] = dxy_dXc[:, 1, 1] = 1 / z
    dxy_dXc[:, 0, 2], dxy_dXc[:, 1, 2] = -x / z, -y / z
    duv_dXc = duv_dxy @ dxy_dXc

    skew = np.zeros((n, 3, 3))  # -[Xc]x, the effect of turning the camera
    skew[:, 0, 1], skew[:, 0, 2] = Xc[:, 2], -Xc[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = -Xc[:, 2], Xc[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = Xc[:, 1], -Xc[:, 0]
    d_point = duv_dXc @ R
    d_camera = np.concatenate([duv_dXc @ skew, -d_point], axis=2)

    d_lens = np.zeros((n, 2, 9))
    d_lens[:, 0, 0], d_lens[:, 1, 1] = xd, yd
    d_lens[:, 0, 2] = d_lens[:, 1, 3] = 1
    d_lens[:, 0, 4], d_lens[:, 1, 4] = fx * x * r2, fy * y * r2
    d_lens[:, 0, 5], d_lens[:, 1, 5] = fx * x * r2 * r2, fy * y * r2 * r2
    d_lens[:, 0, 6], d_lens[:, 1, 6] = fx * 2 * x * y, fy * (r2 + 2 * y * y)
    d_lens[:, 0, 7], d_lens[:, 1, 7] = fx * (r2 + 2 * x * x), fy * 2 * x * y
    d_lens[:, 0, 8], d_lens[:, 1, 8] = fx * x * r2 ** 3, fy * y * r2 ** 3
    return uv - block.obs_xy, d_camera, d_lens, d_point


class _Priors:
    """What is believed about each lens before looking at the pictures."""

    def __init__(self, lens: np.ndarray, centres: np.ndarray, trust: float = 1.0,
                 known: np.ndarray | None = None, known_sigma: float = 0.001):
        self.mean, self.sigma = lens.copy(), np.empty_like(lens)
        for i, (fx, _) in enumerate(zip(lens[:, 0], centres)):
            self.mean[i, 2:4] = centres[i]
            self.sigma[i] = (0.05 * fx, 0.05 * fx, 0.01 * fx, 0.01 * fx, 0.3, 0.3, 0.01, 0.01, 0.3)
        self.sigma *= trust
        if known is not None:  # photos alone barely tell focal length from flying height
            for i in np.flatnonzero(np.isfinite(known)):
                self.mean[i, :2] = known[i]
                self.sigma[i, :2] = np.minimum(self.sigma[i, :2], known_sigma * known[i])
        # Square pixels: fx and fy may only differ slightly.
        self.square = 0.001 * lens[:, 0]


def _turned(block: Block):
    """Cameras with a recorded rotation, and how far each is from it."""
    if block.turns is None:
        return np.zeros(0, int), np.zeros((0, 3))
    cam = np.flatnonzero(np.isfinite(block.turns[:, 0, 0]))
    if not len(cam):
        return cam, np.zeros((0, 3))
    apart = block.R[cam] @ block.turns[cam].transpose(0, 2, 1)
    return cam, Rotation.from_matrix(apart).as_rotvec()


def _cost(block: Block, priors: _Priors):
    uv, _ = see(block.R[block.obs_cam], block.C[block.obs_cam],
                block.lens[block.group[block.obs_cam]], block.X[block.obs_point])
    r = np.linalg.norm(uv - block.obs_xy, axis=1) / block.obs_sigma
    cost = np.where(r <= HUBER, r * r, 2 * HUBER * r - HUBER * HUBER).sum()
    known = np.isfinite(block.tags)
    cost += (((block.C + block.shift - block.tags) / block.tag_sigma)[known] ** 2).sum()
    cost += (((block.X[block.held_point] - block.held_xyz) / block.held_sigma) ** 2).sum()
    cost += (((block.lens - priors.mean) / priors.sigma) ** 2).sum()
    cost += (((block.lens[:, 0] - block.lens[:, 1]) / priors.square) ** 2).sum()
    if block.shift_sigma is not None:
        cost += ((block.shift / block.shift_sigma) ** 2).sum()
    cost += ((_turned(block)[1] / TURN_SIGMA) ** 2).sum()
    return float(cost)


def _system(block: Block, priors: _Priors):
    """Weighted Jacobians split into camera-side and point columns."""
    nc, ng, np_ = len(block.C), len(block.lens), len(block.X)
    lens_at, shift_at = 6 * nc, 6 * nc + 9 * ng
    size = shift_at + 3
    r, d_camera, d_lens, d_point = _jacobians(block)
    norm = np.linalg.norm(r, axis=1) / block.obs_sigma
    weight = np.sqrt(np.minimum(1.0, HUBER / np.maximum(norm, 1e-12))) / block.obs_sigma
    r = (r * weight[:, None]).ravel()
    d_lens[:, :, ~block.lens_free] = 0
    n = len(block.obs_cam)

    shared = np.concatenate([d_camera, d_lens], axis=2) * weight[:, None, None]
    columns = np.concatenate([6 * block.obs_cam[:, None] + np.arange(6),
                              lens_at + 9 * block.group[block.obs_cam][:, None] + np.arange(9)], axis=1)
    rows = np.arange(2 * n).reshape(n, 2)
    c_rows = [np.repeat(rows, 15, axis=1).ravel()]
    c_cols = [np.tile(columns, (1, 2)).ravel()]
    c_vals = [shared.ravel()]
    p_rows = [np.repeat(rows, 3, axis=1).ravel()]
    p_cols = [np.tile(3 * block.obs_point[:, None] + np.arange(3), (1, 2)).ravel()]
    p_vals = [(d_point * weight[:, None, None]).ravel()]
    residuals = [r]
    at = 2 * n

    def add(rows_, cols_, values, side="c"):
        target = (c_rows, c_cols, c_vals) if side == "c" else (p_rows, p_cols, p_vals)
        for store, item in zip(target, (rows_, cols_, values)):
            store.append(np.asarray(item).ravel())

    # GPS positions
    cam, axis = np.nonzero(np.isfinite(block.tags))
    inv = 1 / block.tag_sigma[cam, axis]
    rows_ = at + np.arange(len(cam))
    add(rows_, 6 * cam + 3 + axis, inv)
    if block.shift_sigma is not None:
        add(rows_, shift_at + axis, inv)
    residuals.append((block.C[cam, axis] + block.shift[axis] - block.tags[cam, axis]) * inv)
    at += len(cam)
    # The shift itself
    if block.shift_sigma is not None:
        add(at + np.arange(3), shift_at + np.arange(3), 1 / block.shift_sigma)
        residuals.append(block.shift / block.shift_sigma)
        at += 3
    # Recorded camera angles
    cam, apart = _turned(block)
    if len(cam):
        add(at + np.arange(3 * len(cam)), (6 * cam[:, None] + np.arange(3)).ravel(),
            np.full(3 * len(cam), 1 / TURN_SIGMA))
        residuals.append((apart / TURN_SIGMA).ravel())
        at += 3 * len(cam)
    # Surveyed control
    k = len(block.held_point)
    if k:
        rows_ = at + np.arange(3 * k)
        add(rows_, (3 * block.held_point[:, None] + np.arange(3)).ravel(), 1 / block.held_sigma, "p")
        residuals.append(((block.X[block.held_point] - block.held_xyz) / block.held_sigma).ravel())
        at += 3 * k
    # Lens
    rows_ = at + np.arange(9 * ng)
    add(rows_, lens_at + np.arange(9 * ng), 1 / priors.sigma)
    residuals.append(((block.lens - priors.mean) / priors.sigma).ravel())
    at += 9 * ng
    rows_ = at + np.arange(ng)
    add(rows_, lens_at + 9 * np.arange(ng), 1 / priors.square)
    add(rows_, lens_at + 9 * np.arange(ng) + 1, -1 / priors.square)
    residuals.append((block.lens[:, 0] - block.lens[:, 1]) / priors.square)
    at += ng

    def matrix(rows_, cols_, vals, width):
        return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows_), np.concatenate(cols_))),
                                 shape=(at, width))

    return (matrix(c_rows, c_cols, c_vals, size), matrix(p_rows, p_cols, p_vals, 3 * np_),
            np.concatenate(residuals))


def _blocks(Jp, count) -> np.ndarray:
    """The 3x3 diagonal blocks of Jp' Jp."""
    H = (Jp.T @ Jp).tobsr((3, 3))
    H.sort_indices()
    out = np.zeros((count, 3, 3))
    row = np.repeat(np.arange(count), np.diff(H.indptr))
    diagonal = row == H.indices
    out[row[diagonal]] = H.data[diagonal]
    return out


def _neighbours(X: np.ndarray) -> np.ndarray:
    """An order of the points in which those near each other come together: along strips."""
    if not len(X):
        return np.zeros(0, int)
    across = X[:, 0] - X[:, 0].min()
    strip = np.floor(across / (across.max() / STRIPS + 1e-9))
    return np.lexsort((np.where(strip % 2 == 0, X[:, 1], -X[:, 1]), strip))


def _take_away(S: np.ndarray, WV, W, order: np.ndarray, batch: int = BATCH) -> None:
    """S -= WV W', which is nearly full though each point fills only a few rows of W.

    Points near each other are seen by much the same cameras, so each batch of them
    is a small full matrix, which multiplies many times faster than sparse ones do."""
    columns = (3 * order[:, None] + np.arange(3)).ravel()
    parts = [m.tocsc()[:, columns] for m in (WV, W)]  # each batch is now side by side

    def multiply(start):
        end = min(start + 3 * batch, len(columns))
        inside = [slice(m.indptr[start], m.indptr[end]) for m in parts]
        seen = np.zeros(S.shape[0], bool)
        for m, held in zip(parts, inside):
            seen[m.indices[held]] = True
        rows = np.flatnonzero(seen)
        place = np.cumsum(seen) - 1  # where each camera row sits in the small matrix
        full = []
        for m, held in zip(parts, inside):
            block = np.zeros((len(rows), end - start))
            column = np.repeat(np.arange(end - start), np.diff(m.indptr[start:end + 1]))
            block[place[m.indices[held]], column] = m.data[held]
            full.append(block)
        return rows, full[0] @ full[1].T

    with ThreadPoolExecutor(THREADS) as pool:
        for rows, product in pool.map(multiply, range(0, len(columns), 3 * batch)):
            S[np.ix_(rows, rows)] -= product  # added in turn, so always the same result


def _reduce(Jc, Jp, res, count, damping, order):
    """Eliminate the points, leaving equations for cameras, lens and shift."""
    U = (Jc.T @ Jc).toarray()
    W = (Jc.T @ Jp).tocsr()
    V = _blocks(Jp, count)
    gc, gp = Jc.T @ res, Jp.T @ res
    diag = np.einsum("nii->ni", V)
    V = V + np.eye(3) * (damping * diag + 1e-9)[:, None, :]
    Vinv = sparse.bsr_matrix((np.linalg.inv(V), np.arange(count), np.arange(count + 1)),
                             shape=(3 * count, 3 * count))
    U[np.diag_indices_from(U)] *= 1 + damping
    unused = np.diag(U) == 0  # columns with nothing to solve for, e.g. a fixed shift
    U[unused, unused] = 1.0
    WV = (W @ Vinv).tocsr()
    g = gc - WV @ gp
    _take_away(U, WV, W, order)
    return U, g, W, Vinv, gp


def _moved(block: Block, dc: np.ndarray, dp: np.ndarray) -> Block:
    nc, ng = len(block.C), len(block.lens)
    cameras = dc[:6 * nc].reshape(nc, 6)
    turn = Rotation.from_rotvec(cameras[:, :3]).as_matrix()
    new = Block(**vars(block))
    new.R = turn @ block.R
    new.C = block.C + cameras[:, 3:]
    new.lens = block.lens + dc[6 * nc:6 * nc + 9 * ng].reshape(ng, 9) * block.lens_free
    new.shift = block.shift + dc[6 * nc + 9 * ng:]
    new.X = block.X + dp.reshape(-1, 3)
    return new


def _settle(block: Block) -> Block:
    """Move each point to where the cameras, held as they are, now put it.

    Focal length and flying height trade against each other along a curved path, with
    every tie point moving in depth. Without this the straight steps of the solver
    overshoot that curve and it creeps, or stops, far from the answer.
    """
    cam, point, count = block.obs_cam, block.obs_point, len(block.X)
    r, _, _, J = _jacobians(block)
    norm = np.linalg.norm(r, axis=1) / block.obs_sigma
    weight = np.minimum(1.0, HUBER / np.maximum(norm, 1e-12)) / block.obs_sigma ** 2
    JtJ = np.einsum("n,nij,nik->njk", weight, J, J).reshape(len(cam), 9)
    Jtr = np.einsum("n,nij,ni->nj", weight, J, r)
    V = np.column_stack([np.bincount(point, JtJ[:, i], count) for i in range(9)]).reshape(count, 3, 3)
    g = np.column_stack([np.bincount(point, Jtr[:, i], count) for i in range(3)])
    diag = np.einsum("nii->ni", V)
    V = V + np.eye(3) * (1e-6 * diag + 1e-9)[:, None, :]
    held = block.held_point
    if len(held):
        V[held] += np.eye(3) / block.held_sigma[:, None, :] ** 2
        g[held] += (block.X[held] - block.held_xyz) / block.held_sigma ** 2
    new = Block(**vars(block))
    new.X = block.X - np.linalg.solve(V, g[:, :, None])[:, :, 0]
    return new


def adjust(block: Block, centres: np.ndarray, progress=None, iterations: int = 60):
    """Levenberg-Marquardt. Returns (block, sigma of each camera position and angle)."""
    priors = _Priors(block.lens, centres, block.lens_trust, block.known_focal, block.known_sigma)
    order = _neighbours(block.X)
    damping, cost = 1e-4, _cost(block, priors)
    for step in range(iterations):
        if progress:
            progress(step / iterations)
        Jc, Jp, res = _system(block, priors)
        while True:
            S, g, W, Vinv, gp = _reduce(Jc, Jp, res, len(block.X), damping, order)
            dc = np.linalg.solve(S, -g)
            dp = -(Vinv @ (gp + W.T @ dc))
            trial = _settle(_moved(block, dc, dp))
            trial_cost = _cost(trial, priors)
            if trial_cost < cost or damping > 1e8:
                break
            damping *= 10
        if not trial_cost < cost:
            break
        gain = (cost - trial_cost) / cost
        block, cost, damping = trial, trial_cost, max(damping / 10, 1e-7)
        if gain < 1e-7:
            break

    Jc, Jp, res = _system(block, priors)
    S = _reduce(Jc, Jp, res, len(block.X), 0.0, order)[0]
    free = max(len(res) - (6 * len(block.C) + 3 * len(block.X)), 1)
    sigma0 = float(res @ res) / free
    spread = np.sqrt(np.abs(np.diag(np.linalg.pinv(S, hermitian=True))) * sigma0)
    return block, spread[:6 * len(block.C)].reshape(-1, 6)


def undistort(lens: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Pixels to ideal image coordinates (x/z, y/z)."""
    fx, fy, cx, cy, k1, k2, p1, p2 = lens.T[:8]
    k3 = lens[:, 8] if lens.shape[1] > 8 else 0.0
    xd, yd = (xy[:, 0] - cx) / fx, (xy[:, 1] - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(20):
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        x, y = ((xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / radial,
                (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / radial)
    return np.column_stack([x, y])


def triangulate(R, C, lens, xy, sigma: float = 2.0):
    """Where rays through the given pixels meet. Returns (point, miss in pixels) or None.

    Cameras are held fixed. A mark that disagrees with the others is given less
    say, so its miss stands out instead of being shared around.
    """
    if len(C) < 2:
        return None
    ideal = undistort(lens, xy)
    rays = np.einsum("nji,nj->ni", R, np.column_stack([ideal, np.ones(len(C))]))
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    A = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
    total = A.sum(0)
    if np.linalg.eigvalsh(total)[0] < 1e-6 * len(C):  # rays almost parallel
        return None
    X = np.linalg.solve(total, np.einsum("nij,nj->i", A, C))
    for _ in range(15):
        uv, _ = see(R, C, lens, np.tile(X, (len(C), 1)))
        r = uv - xy
        J = np.empty((len(C), 2, 3))
        for axis in range(3):
            nudge = np.zeros(3)
            nudge[axis] = 0.01
            J[:, :, axis] = (see(R, C, lens, np.tile(X + nudge, (len(C), 1)))[0] - uv) / 0.01
        miss = np.linalg.norm(r, axis=1)
        w = np.minimum(1.0, sigma / np.maximum(miss, 1e-9))
        H = np.einsum("n,nij,nik->jk", w, J, J)
        step = np.linalg.solve(H, -np.einsum("n,nij,ni->j", w, J, r))
        X = X + step
        if np.linalg.norm(step) < 1e-5:
            break
    return X, np.linalg.norm(see(R, C, lens, np.tile(X, (len(C), 1)))[0] - xy, axis=1)
