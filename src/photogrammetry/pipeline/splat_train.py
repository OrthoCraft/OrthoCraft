"""Train a splat of one small area and draw it straight down.

Run by splatfill with the splat environment's Python, which has torch and gsplat and none of the
app's own packages. splat_train.py <folder>: reads scene.json, points.npz and views/, writes
ortho.png (RGBA). Progress goes to stdout as "@@ fraction".
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gsplat import MCMCStrategy, rasterization
from PIL import Image
from scipy.spatial import cKDTree

try:
    from fused_ssim import fused_ssim  # the same score in one GPU pass: about a quarter faster
except ImportError:
    fused_ssim = None

STEPS = 15_000  # unless the scene says
CAP = 400_000  # most splats, unless the scene says
TILE = 512  # pixels square of a photo trained on at a time


def main(folder: Path) -> None:
    device = "cuda"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    scene = json.load(open(folder / "scene.json"))
    pixel, width, height = scene["pixel"], scene["width"], scene["height"]
    steps = scene.get("steps", STEPS)
    # everything is measured from the middle of the part
    middle = np.array([scene["west"] + width * pixel / 2, scene["north"] - height * pixel / 2,
                       scene["high"]])
    views = []
    for v in scene["views"]:
        with np.load(folder / "views" / v["file"]) as data:
            image, valid = torch.from_numpy(data["image"]), torch.from_numpy(data["valid"])
        marked = valid.nonzero()
        if not len(marked):
            continue
        R = np.array(v["R"])
        viewmat = np.eye(4)
        viewmat[:3, :3], viewmat[:3, 3] = R, -R @ (np.array(v["C"]) - middle)
        views.append((image, valid, marked,
                      torch.tensor(viewmat, dtype=torch.float32, device=device), v))

    with np.load(folder / "points.npz") as data:
        xyz, rgb = data["xyz"] - middle, data["rgb"] / 255.0
    near = cKDTree(xyz).query(xyz, 4, workers=-1)[0][:, 1:].mean(axis=1).clip(0.004, 0.2)

    def parameter(value):
        return torch.nn.Parameter(torch.tensor(value, dtype=torch.float32, device=device))

    n = len(xyz)
    params = torch.nn.ParameterDict(dict(
        means=parameter(xyz),
        scales=parameter(np.log(near * 0.7)[:, None].repeat(3, 1)),
        quats=parameter(np.tile([1.0, 0, 0, 0], (n, 1))),
        opacities=parameter(np.full(n, math.log(0.3 / 0.7))),
        sh0=parameter(((rgb - 0.5) / 0.28209479)[:, None, :]),
        shN=parameter(np.zeros((n, 0, 3))),  # one colour from every side
    )).to(device)
    rates = dict(means=1.5e-3, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=1.25e-4)
    optimizers = {k: torch.optim.Adam([params[k]], lr=r, eps=1e-15) for k, r in rates.items()}
    slow = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], 0.01 ** (1 / steps))
    strategy = MCMCStrategy(cap_max=scene.get("cap", CAP), refine_start_iter=500, refine_stop_iter=int(steps * 0.8),
                            refine_every=100, noise_lr=5e4, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()

    def draw(viewmat, K, w, h, model="pinhole"):
        colour, alpha, info = rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
            viewmat[None], K[None], w, h, sh_degree=0, packed=True, near_plane=0.1,
            far_plane=2000.0, camera_model=model)
        return colour[0], alpha[0], info

    window = torch.hann_window(11, periodic=False, device=device)
    window = torch.outer(window, window)
    window = (window / window.sum()).expand(3, 1, 11, 11)

    def ssim(a, b):
        a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
        if fused_ssim is not None:
            return fused_ssim(a, b, padding="valid")  # the drawn picture first: it gets the gradient

        def blur(x):
            return F.conv2d(x, window, groups=3)

        ma, mb = blur(a), blur(b)
        va, vb, vab = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
        return (((2 * ma * mb + 1e-4) * (2 * vab + 9e-4))
                / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))).mean()

    def tile():
        """Part of a photo around a random pixel of the strip."""
        image, valid, marked, viewmat, v = views[rng.integers(len(views))]
        h, w = valid.shape
        tw, th = min(TILE, w), min(TILE, h)
        r, c = marked[rng.integers(len(marked))].tolist()
        x = min(max(c - int(rng.integers(tw)), 0), w - tw)
        y = min(max(r - int(rng.integers(th)), 0), h - th)
        K = torch.tensor([[v["fx"], 0, v["cx"] - x], [0, v["fy"], v["cy"] - y], [0, 0, 1]],
                         dtype=torch.float32, device=device)
        truth = image[y:y + th, x:x + tw].to(device).float() / 255
        return viewmat, K, tw, th, truth, valid[y:y + th, x:x + tw].to(device)[..., None]

    for step in range(steps):
        viewmat, K, w, h, truth, mask = tile()
        colour, _, info = draw(viewmat, K, w, h)
        colour = torch.where(mask, colour, truth)
        loss = ((0.8 * (colour - truth).abs().mean() + 0.2 * (1 - ssim(colour, truth)))
                / mask.float().mean()
                + 0.01 * torch.sigmoid(params["opacities"]).mean()
                + 0.01 * torch.exp(params["scales"]).mean())
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info,
                                    lr=slow.get_last_lr()[0])
        slow.step()
        if (step + 1) % 250 == 0:
            print(f"@@ {(step + 1) / steps:.3f}", flush=True)

    with torch.no_grad():
        viewmat = torch.tensor([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 500], [0, 0, 0, 1]],
                               dtype=torch.float32, device=device)
        K = torch.tensor([[1 / pixel, 0, width / 2], [0, 1 / pixel, height / 2], [0, 0, 1]],
                         dtype=torch.float32, device=device)
        colour, alpha, _ = draw(viewmat, K, width, height, "ortho")
        picture = torch.cat([colour, alpha], -1).clamp(0, 1)
        Image.fromarray((picture * 255 + 0.5).byte().cpu().numpy()).save(folder / "ortho.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
