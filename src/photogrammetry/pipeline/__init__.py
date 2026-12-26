"""Processing stages.

This is where the pipeline plugs into the UI. A stage becomes runnable when its
`run` is set. It receives the Project and a progress callback
`progress(fraction, message)` between them with a folder for its working files,
works on a background thread, and returns (Products, Results), which the UI
stores and displays.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from photogrammetry.core.project import Products, Project, Results

from . import align, dense, ortho, sparse

Progress = Callable[[float, str], None]
Runner = Callable[[Project, Path, Progress], tuple[Products, Results]]


@dataclass
class Stage:
    key: str
    title: str
    detail: str
    run: Runner | None = None


STAGES = [
    Stage("align", "Calibration", "Camera positions, lens and sparse points, tied to your control",
          align.run),
    Stage("sparse", "Sparse Point Cloud", "Tie points, cameras and control points in 3D",
          sparse.run),
    Stage("dense", "Dense Point Cloud", "Builds a detailed point cloud from the calibrated photos",
          dense.run),
    Stage("splat", "Gaussian Splat", "Trains a photorealistic 3D scene for viewing"),
    Stage("mesh", "Mesh", "Colorized surface from the dense cloud"),
    Stage("ortho", "Orthomosaic", "Georeferenced GeoTIFF on the Dense Point Cloud, or the tie points without one",
          ortho.run),
]
