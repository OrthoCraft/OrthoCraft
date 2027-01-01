"""Processing options, saved with the project."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

# Keypoints image scale: how large a photo is when features are found on it.
SCALES = ((2.0, "2"), (1.0, "1"), (0.75, "3/4"), (0.5, "1/2"), (0.25, "1/4"), (0.125, "1/8"))
AUTO_KEYPOINTS = 10000
TEMPLATES = (("grid", "Nadir Grid"), ("oblique", "Oblique Grid"),
             ("corridor", "Large Scale and Corridor"), ("free", "Free Flight or Terrestrial"),
             ("custom", "Custom"))


@dataclass
class CalibrationOptions:
    template: str = "grid"  # which photos are compared with which
    pipeline: str = "standard"  # standard, alternative, accurate
    image_scale: float = 1.0
    keypoints_mode: str = "auto"  # auto, custom
    keypoints: int = AUTO_KEYPOINTS
    neighbours_mode: str = "auto"  # auto, custom
    neighbours: int = 24  # nearest photos each one is compared with, when custom
    gpu_placing: bool = False  # place the photos on the graphics card
    match_cap_mode: str = "auto"  # auto uses every match, custom at most match_cap a pair
    match_cap: int = 300
    internal: str = "all"  # all, leading, prior, none
    joint_control: bool = True  # solve the lens and the control points together
    external: str = "standard"  # low, standard, high: trust in the GPS positions
    # Matching, for the custom template
    use_time: bool = True
    time_neighbours: int = 2
    use_triangulation: bool = True
    use_distance: bool = False
    relative_distance: float = 3.0  # times the typical spacing between shots
    use_points: bool = True  # pair photos that show the same ground point
    pairs_per_point: int = 5
    time_across_cameras: bool = False
    verified_matching: bool = False
    rematch: bool | str = True  # search for more pairs once placed: True, False or "auto"
    auto_itps: bool = False  # tie points where straight edges cross
    relative_confidence: bool = True  # also make a cloud coloured by confidence
    vertex_conversion: bool = False  # marked points that are Off tie photos together
    # Outputs
    export_cameras: bool = True
    ortho_preview: bool = True

    @property
    def max_keypoints(self) -> int:
        return self.keypoints if self.keypoints_mode == "custom" else AUTO_KEYPOINTS

    @classmethod
    def of(cls, project) -> "CalibrationOptions":
        saved = project.settings.get("calibration", {})
        return cls(**{f.name: saved[f.name] for f in fields(cls) if f.name in saved})

    def store(self, project) -> None:
        project.settings["calibration"] = asdict(self)


# Dense cloud point density: (key, title, point spacing in pixels of the scaled photo).
DENSITIES = (("low", "Low", 16), ("optimal", "Optimal", 4), ("high", "High", 1))


# Which program measures depth: OpenMVS, or COLMAP kept as the backup.
ENGINES = (("openmvs", "OpenMVS"), ("colmap", "COLMAP"))


@dataclass
class DenseOptions:
    engine: str = "openmvs"
    scale: float = 0.5  # the photo size depth is measured on
    density: str = "high"
    min_matches: int = 3  # photos that must agree on a point
    window: int = 11  # side of the patch compared between photos (COLMAP only)
    cross_check: bool = True  # compare depth maps between photos; about twice the time
    noise: str = "medium"  # off, light, medium, strong: see core.denoise
    thin: bool = True  # fewer points on flat surfaces: see core.thin
    edge_cleanup: str = "off"  # off, normal, strong: see core.edgeclean
    blend: float = 0.3048  # metres over which fine detail hands over, outside its outline
    # fewer: spaced and thinned like the rest; more: twice as close, flat ground thinned;
    # all: every point measured
    fine_points: str = "fewer"

    def pixels(self) -> int:
        """Point spacing, in pixels of the scaled photo."""
        return next(p for key, _, p in DENSITIES if key == self.density)

    def spacing(self, gsd: float) -> float:
        return gsd / self.scale * self.pixels()

    @classmethod
    def of(cls, project) -> "DenseOptions":
        saved = project.settings.get("dense")
        if saved is None:  # projects saved with the earlier Survey / Fast choice
            return cls(scale=0.25 if project.settings.get("dense_detail") == "fast" else 0.5)
        return cls(**{f.name: saved[f.name] for f in fields(cls) if f.name in saved})

    def store(self, project) -> None:
        project.settings["dense"] = asdict(self)


def dense_changed(project) -> bool:
    """Whether the dense settings differ from those the last cloud was made with."""
    used = project.settings.get("dense_used")
    if used is None:
        return False
    now = asdict(DenseOptions.of(project))
    before = {"engine": "colmap", **used}  # clouds made before there was a choice
    if before["engine"] == now["engine"] == "openmvs":
        before["window"] = now["window"]  # it has no say there
    # A cloud from before the choice is not out of date just because the default moved.
    if "engine" not in used:
        before["engine"] = now["engine"]
    before.setdefault("thin", now["thin"])
    before["fine_points"] = now["fine_points"]
    before["blend"] = now["blend"]  # fine detail can be added again without a new cloud
    before["edge_cleanup"] = now["edge_cleanup"]  # applied to the cloud as it is
    return before != now


# Smoothing of the dense surface the photos are draped on: (key, title).
SMOOTHING = (("off", "Off"), ("sharp", "Sharp"), ("medium", "Medium"), ("smooth", "Smooth"))


@dataclass
class OrthoOptions:
    """Orthomosaic and surface settings. Lengths are in the project's unit."""

    resolution: int = 1  # orthomosaic pixel, in ground sample distances; 0 = custom
    custom: float = 0.1  # the pixel size when resolution is 0
    noise_filter: bool = False  # drop small spikes from the dense surface
    smoothing: str = "medium"
    dsm_cell: float = 3.0  # cm, whatever the project's unit: the dense surface model's cells
    opaque: bool = False  # also a GeoTIFF without transparency
    tiles: bool = False  # Google Maps tiles and KML
    grid_xyz: bool = False  # the surface as points on a grid
    grid_las: bool = False
    grid_laz: bool = False
    grid_spacing: float = 3.0
    dtm: bool = False  # ground model
    classified_ground: bool = True  # make it from the classified points, when there are some
    dtm_resolution: int = 5  # in ground sample distances
    contour_shp: bool = False
    contour_dxf: bool = False
    contour_pdf: bool = False
    contour_base: float = 0.0
    contour_interval: float = 1.0
    contour_resolution: float = 3.0
    contour_vertices: int = 20  # shorter lines are left out
    fill_hidden: bool = True  # colour ground no photo could see; False leaves it transparent

    @classmethod
    def of(cls, project) -> "OrthoOptions":
        saved = project.settings.get("ortho")
        if saved is None:
            metric = project.crs.unit == "m"
            return cls(custom=0.03, grid_spacing=1.0, contour_interval=0.5,
                       contour_resolution=1.0) if metric else cls()
        # Contours, the ground model and grid points are made and exported in the 3D View now.
        return cls(**{f.name: saved[f.name] for f in fields(cls)
                      if f.name in saved and f.name not in MOVED})

    def store(self, project) -> None:
        project.settings["ortho"] = asdict(self)


MOVED = ("contour_shp", "contour_dxf", "contour_pdf", "dtm", "grid_xyz", "grid_las",
         "grid_laz")


def ortho_changed(project) -> bool:
    """Whether the settings differ from those the last orthomosaic was made with."""
    used = project.settings.get("ortho_used")
    # Settings added since then were not a choice: it was made with their defaults.
    if used is None:
        return False
    used = {k: v for k, v in used.items() if k not in MOVED}
    return {**asdict(OrthoOptions()), **used} != asdict(OrthoOptions.of(project))


# Gaussian splat training length: (key, title, training steps).
SPLAT_QUALITIES = (("preview", "Preview", 7_000), ("standard", "Standard", 15_000),
                   ("high", "High", 30_000))


@dataclass
class SplatOptions:
    quality: str = "standard"
    scale: float = 0.25  # the photo size the splat learns from
    max_splats: int = 2_000_000
    mcmc: bool = True  # keeps the number of splats at or under max_splats
    exposure: bool = True  # evens out brightness differences between photos
    antialias: bool = True  # Mip-Splatting style, for less shimmer when zoomed out

    def steps(self) -> int:
        return next(n for key, _, n in SPLAT_QUALITIES if key == self.quality)

    @classmethod
    def of(cls, project) -> "SplatOptions":
        saved = project.settings.get("splat", {})
        return cls(**{f.name: saved[f.name] for f in fields(cls) if f.name in saved})

    def store(self, project) -> None:
        project.settings["splat"] = asdict(self)


# Settings that can be applied to a finished alignment without matching again.
_REFINE = ("internal", "joint_control", "external", "relative_confidence", "auto_itps",
           "vertex_conversion")
_MATCHING = ("use_time", "time_neighbours", "use_triangulation", "use_distance",
             "relative_distance", "use_points", "pairs_per_point", "time_across_cameras")
_OUTPUT_ONLY = ("export_cameras", "ortho_preview", "gpu_placing")  # no new run needed


def changed_since(project) -> str:
    """What the last result needs after a settings change: "", "optimize" or "run"."""
    used = project.results.options
    if not used:
        return ""
    now = CalibrationOptions.of(project)
    before = CalibrationOptions(**{f.name: used[f.name] for f in fields(CalibrationOptions)
                                   if f.name in used})
    skip = set(_OUTPUT_ONLY)
    if now.template != "custom":
        skip |= set(_MATCHING)
    if now.keypoints_mode != "custom":
        skip.add("keypoints")
    if now.neighbours_mode != "custom":
        skip.add("neighbours")
    if now.match_cap_mode != "custom":
        skip.add("match_cap")
    different = {f.name for f in fields(CalibrationOptions)
                 if f.name not in skip and getattr(now, f.name) != getattr(before, f.name)}
    # Switching to or from the accurate pipeline only changes how the result is refined.
    if "pipeline" in different and "alternative" not in (now.pipeline, before.pipeline):
        different = (different - {"pipeline"}) | {"external"}
    if not different:
        return ""
    return "optimize" if different <= set(_REFINE) else "run"
