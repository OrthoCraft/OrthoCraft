"""The sparse point cloud: every matched tie point, placed with the calibrated cameras."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from ..core.preview import calibration_key
from ..core.project import UNITS, Products, Project, Results
from .ortho import _cameras, _tie_points


def run(project: Project, folder: Path, progress) -> tuple[Products, Results]:
    """folder is the calibration's working folder."""
    results = project.results
    if not results.model or results.simulated:
        raise ValueError("Run Calibration first.")
    cameras = _cameras(project)
    if len(cameras) < 3:
        raise ValueError("The calibrated photos can't be found. Use Relink Photos on the Photos page.")
    progress(0.05, "Placing the tie points")
    points, ids = _tie_points(folder, cameras, numbered=True)
    progress(0.7, "Colouring the points")
    with np.load(folder / "model.npz") as data:
        colour = data["colour"][ids]
    xyz = points / UNITS[project.crs.unit]  # project units from the model origin
    progress(0.85, "Saving the sparse point cloud")
    out = folder.parent / "sparse"
    out.mkdir(parents=True, exist_ok=True)
    unfinished, cloud = out / "sparse.new.npz", out / "sparse.npz"
    np.savez_compressed(unfinished, xyz=xyz.astype(np.float32), rgb=colour,
                        origin=np.array(results.model["origin"], float),
                        key=np.array(calibration_key(results)),
                        made=np.array(datetime.now().isoformat(timespec="seconds")))
    unfinished.replace(cloud)
    products = Products(**vars(project.products))
    products.sparse = str(cloud)
    return products, results
