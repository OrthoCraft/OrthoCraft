"""Which pictures of the site the quality report can show."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .options import CalibrationOptions
from .project import Project, Results

ORTHO_STALE = "ortho_not_current"  # keys in the project's settings


def calibration_key(results: Results) -> str:
    """Changes whenever the cameras do."""
    data = [(c.photo, c.computed, c.rotation) for c in results.cameras]
    return hashlib.sha1(json.dumps(data).encode()).hexdigest()[:10]


def full_is_current(project: Project) -> bool:
    path = project.products.orthomosaic
    return bool(path) and Path(path).exists() and not project.settings.get(ORTHO_STALE)


def preview_is_current(project: Project) -> bool:
    path = project.products.preview
    return (bool(path) and Path(path).exists()
            and Path(path).stem.endswith(calibration_key(project.results)))


def needs_preview(project: Project) -> bool:
    """Whether the report is meant to show the site and has nothing current to show."""
    results = project.results
    return bool(CalibrationOptions.of(project).ortho_preview and results.model
                and not results.simulated and not full_is_current(project)
                and not preview_is_current(project))
