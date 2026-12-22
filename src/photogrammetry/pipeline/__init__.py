"""Processing stages.

This is where the pipeline plugs into the UI. A stage becomes runnable when its
`run` is set. It receives the Project and a progress callback
`progress(fraction, message)`, works on a background thread, and returns
(Products, Results), which the UI stores and displays.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from photogrammetry.core.project import Products, Project, Results

Progress = Callable[[float, str], None]
Runner = Callable[[Project, Progress], tuple[Products, Results]]


@dataclass
class Stage:
    key: str
    title: str
    detail: str
    run: Runner | None = None


STAGES = [
    Stage("align", "Align photos", "Camera positions, calibration and sparse points (pycolmap)"),
    Stage("dense", "Dense point cloud", "Multi-view stereo on the GPU (C++/CUDA)"),
    Stage("mesh", "3D mesh", "Colorized surface from the dense cloud"),
    Stage("dsm", "Surface model (DSM)", "Gridded elevations"),
    Stage("ortho", "Orthomosaic", "Georeferenced GeoTIFF (C++/CUDA)"),
    Stage("splat", "Gaussian splats", "Photorealistic scene training (gsplat)"),
]
