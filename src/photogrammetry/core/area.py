"""The processing area: closed outlines on the AREA layer limit dense processing to them."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import linework
from .project import KIND_POLYGON, UNITS, Feature, Project

LAYER = "AREA"
FINE = "FINE"  # outlines whose ground is measured on full size photos
MARGIN = 3.0  # metres kept beyond the outline, so its edge is complete
FINE_CELL = 0.03  # metres: fine outlines are mapped closely, so a narrow blend still shows
CELL = 0.25  # metres


def outlines(project: Project, layer: str = LAYER) -> list[np.ndarray]:
    """Each outline's (east, north) corners, in project units."""
    tolerance = 0.05 / UNITS[project.crs.unit]
    found = []
    for f in project.features:
        if f.layer == layer and f.kind == KIND_POLYGON and len(f.vertices) >= 3:
            flat = Feature(f.layer, f.kind, [[e, n, 0.0] for e, n, _ in f.vertices],
                                    f.segments)
            found.append(np.asarray(linework.tessellate(flat, tolerance)[0], float)[:, :2])
    return found


class Area:
    """Which ground is inside the outlines (or within MARGIN of them)."""

    def __init__(self, polygons: list[np.ndarray], margin: float = MARGIN, cell: float = CELL):
        """polygons: (n, 2) corners in metres."""
        self.cell = cell
        corners = np.vstack(polygons)
        self.low = corners.min(0) - margin - cell
        size = np.ceil((corners.max(0) + margin + cell - self.low) / cell).astype(int) + 1
        image = Image.new("1", (int(size[0]), int(size[1])))
        draw = ImageDraw.Draw(image)
        for polygon in polygons:
            xy = [tuple(p) for p in (polygon - self.low) / cell]
            draw.polygon(xy, fill=1, outline=1)
            draw.line(xy + xy[:1], fill=1, width=int(2 * margin / cell) + 1, joint="curve")
            r = margin / cell
            for x, y in xy:  # round the corners of the margin
                draw.ellipse((x - r, y - r, x + r, y + r), fill=1)
        self.mask = np.array(image, dtype=bool)

    @classmethod
    def of(cls, project: Project, origin: np.ndarray, layer: str = LAYER,
           margin: float = MARGIN, cell: float = CELL) -> "Area | None":
        """The project's outlines in metres from origin, or None if there are none."""
        unit = UNITS[project.crs.unit]
        polygons = [(p - origin[:2]) * unit for p in outlines(project, layer)]
        return cls(polygons, margin, cell) if polygons else None

    def share(self, xy: np.ndarray, width: float) -> np.ndarray:
        """1 inside, falling to 0 at width metres outside. For an area made with no margin."""
        if not hasattr(self, "away"):
            self.away = ndimage.distance_transform_edt(~self.mask) * self.cell
        column, row = np.floor((np.asarray(xy)[:, :2] - self.low) / self.cell).astype(np.int64).T
        height, wide = self.mask.shape
        inside = (column >= 0) & (column < wide) & (row >= 0) & (row < height)
        out = np.zeros(len(column), np.float32)
        out[inside] = np.clip(1 - self.away[row[inside], column[inside]] / width, 0, 1)
        return out

    def contains(self, xy: np.ndarray) -> np.ndarray:
        column, row = np.floor((np.asarray(xy)[:, :2] - self.low) / self.cell).astype(np.int64).T
        height, width = self.mask.shape
        inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
        out = np.zeros(len(column), bool)
        out[inside] = self.mask[row[inside], column[inside]]
        return out
