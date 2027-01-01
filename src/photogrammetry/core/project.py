"""The project model and its JSON file format (.octo).

World coordinates are always (easting, northing, elevation) as doubles in the
project's coordinate system and unit. Elevation uses the same unit as E and N.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

FORMAT_VERSION = 1
PROJECT_SUFFIX = ".octo"
OLD_SUFFIXES = (".pxlc", ".pgproj")  # still open, and save back under their own names

ROLE_CONTROL = "control"
ROLE_CHECK = "check"
ROLE_OFF = "off"
ROLES = (ROLE_CONTROL, ROLE_CHECK, ROLE_OFF)

# Which half of a point's survey counts.
USE_BOTH, USE_POSITION, USE_HEIGHT = "both", "position", "height"
USES = (USE_BOTH, USE_POSITION, USE_HEIGHT)

KIND_LINE = "line"
KIND_POLYGON = "polygon"
KIND_POINT = "point"

# Metres per unit.
UNITS = {"m": 1.0, "ft": 0.3048, "us-ft": 1200.0 / 3937.0}
UNIT_LABELS = {"m": "Metre", "ft": "International foot", "us-ft": "US survey foot"}


@dataclass
class CoordinateSystem:
    kind: str = "local"  # "local" or "projected"
    epsg: int | None = None
    name: str = "Local (arbitrary)"
    unit: str = "us-ft"
    vertical: str = "Local / arbitrary"
    # "GEOID12B" or an imported grid's path: photo heights are converted from ellipsoid to geoid
    geoid: str = ""
    wkt: str = ""  # the system itself, for one loaded from a .prj that has no EPSG code

    @property
    def is_local(self) -> bool:
        return self.kind == "local"

    @property
    def decimals(self) -> int:
        return 4 if self.unit == "m" else 3


@dataclass
class Photo:
    path: str
    lat: float | None = None
    lon: float | None = None
    alt: float | None = None  # metres, as recorded by the aircraft
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    timestamp: str = ""
    camera: str = ""
    width: int = 0
    height: int = 0
    focal_mm: float | None = None
    acc_h: float | None = None  # metres, only when the file records RTK accuracy
    acc_v: float | None = None
    rtk_flag: int | None = None  # DJI: 50 fixed, 34 float, 16 none; None if not recorded
    enabled: bool = True
    quality: str = ""  # flags from the blur and exposure check; empty if not run
    rel_alt: float | None = None  # metres above take-off
    focal_35: float | None = None  # 35 mm equivalent focal length
    serial: str | None = None  # "camera 123" or "drone 123"; "" if the file has none, None if not read
    source: str = ""  # where the position came from: a key of core.geotags.SOURCES
    replaced_flag: int | None = None  # rtk_flag of the photo's own position, once replaced

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def geolocated(self) -> bool:
        return self.lat is not None and self.lon is not None


@dataclass
class GroundPoint:
    name: str
    e: float
    n: float
    z: float
    role: str = ROLE_CONTROL
    acc_h: float = 0.02
    acc_v: float = 0.02
    description: str = ""
    marks: dict[str, list[float]] = field(default_factory=dict)  # photo path -> [px, py]
    auto: list[str] = field(default_factory=list)  # marked photos found by auto-mark
    # Auto-mark's spot on photos marked by hand. Only shown, never used in any calculation.
    compare: dict[str, list[float]] = field(default_factory=dict)
    use: str = USE_BOTH
    reason: str = ""  # why it is turned off, in the user's words

    @property
    def uses_position(self) -> bool:
        return self.use != USE_HEIGHT

    @property
    def uses_height(self) -> bool:
        return self.use != USE_POSITION

    def off(self, computed) -> tuple[float, float, float]:
        """computed minus surveyed, with nan for a half of the survey that isn't used."""
        nan = float("nan")
        return (computed[0] - self.e if self.uses_position else nan,
                computed[1] - self.n if self.uses_position else nan,
                computed[2] - self.z if self.uses_height else nan)

    def set_mark(self, path: str, value: list[float] | None) -> None:
        """A mark made by hand, or with None, cleared."""
        if path in self.auto:  # now yours, or gone
            self.auto.remove(path)
            if value:
                self.compare[path] = self.marks[path]
        if value:
            self.marks[path] = value
        else:
            self.marks.pop(path, None)
            self.compare.pop(path, None)

    def clear_auto(self) -> None:
        for path in self.auto:
            self.marks.pop(path, None)
        self.auto, self.compare = [], {}


@dataclass
class Layer:
    name: str
    color: str
    visible: bool = True
    locked: bool = False  # no new lines or edits
    elevations: bool = True  # False: exported flat
    export: bool = True
    breakline: bool = False  # its lines shape the exported surface


@dataclass
class Feature:
    layer: str
    kind: str
    vertices: list[list[float | None]]  # [e, n, z]; z is None when unknown
    segments: list = field(default_factory=list)  # see core.linework; empty: all straight
    typed: list[int] = field(default_factory=list)  # vertices whose elevation was typed in
    sources: list[str] = field(default_factory=list)  # where each elevation came from: see
    # core.linework.SOURCES. Empty in projects from before it was recorded.
    name: str = ""  # Fine Detail outlines only: stays with the outline when others are deleted
    hidden: bool = False  # this one line isn't drawn, picked or exported


@dataclass
class CameraResult:
    photo: str
    calibrated: bool = True
    initial: list[float] | None = None
    computed: list[float] | None = None
    opk: list[float] | None = None  # omega, phi, kappa in degrees
    sigma_xyz: list[float] | None = None
    sigma_opk: list[float] | None = None
    acc_h: float | None = None  # stated accuracy of the initial position, project units
    acc_v: float | None = None
    rotation: list[float] | None = None  # world to camera, row by row
    lens: int = 0


@dataclass
class PointResult:
    computed: list[float]
    images: int = 0
    reprojection_px: float | None = None
    marks: dict[str, float] = field(default_factory=dict)  # photo name: miss in pixels


@dataclass
class Results:
    """What the processing pipeline hands back. Empty until it has run."""

    simulated: bool = False
    cameras: list[CameraResult] = field(default_factory=list)
    points: dict[str, PointResult] = field(default_factory=dict)
    reprojection_px: float | None = None
    tie_points: int | None = None
    gsd: float | None = None
    area: float | None = None  # square project units
    focal_initial_px: float | None = None
    focal_optimized_px: float | None = None
    shift: list[float] | None = None  # GPS positions minus where control puts them
    model: dict | None = None  # origin and lens, to project points into aligned photos
    inputs: str = ""  # fingerprint of the control and marks used
    options: dict = field(default_factory=dict)  # settings the result was made with
    seconds: float | None = None  # how long the full run took
    intersections: int = 0  # automatic intersection tie points
    used: dict = field(default_factory=dict)  # points and marks the cameras were fitted to
    geoid: str | None = None  # crs.geoid when it was made; None before that was recorded
    made: str = ""  # when the calibration was made; "" before that was recorded
    serials: list[str] | None = None  # serial number behind each lens, "" for none


@dataclass
class Products:
    orthomosaic: str = ""
    dsm: str = ""
    sparse_dsm: str = ""
    overlap: str = ""
    point_cloud: str = ""
    mesh: str = ""
    confidence_cloud: str = ""  # tie points coloured by how reliable they are
    sparse: str = ""  # every tie point, for the Sparse Point Cloud page
    preview: str = ""  # low resolution orthomosaic, only for the quality report
    dense: str = ""  # dense point cloud
    dem: str = ""  # bare ground, made from the ground class


def default_layers() -> list[Layer]:
    return [
        Layer("BREAKLINE", "#33e0ff", breakline=True),
        Layer("AREA", "#ffffff"),  # core.area: what gets processed
        Layer("FINE", "#00e5ff"),  # core.area: where full size photos are used
    ]


@dataclass
class Project:
    name: str = "Untitled"
    crs: CoordinateSystem = field(default_factory=CoordinateSystem)
    photos: list[Photo] = field(default_factory=list)
    points: list[GroundPoint] = field(default_factory=list)
    layers: list[Layer] = field(default_factory=default_layers)
    features: list[Feature] = field(default_factory=list)
    products: Products = field(default_factory=Products)
    results: Results = field(default_factory=Results)
    settings: dict = field(default_factory=dict)  # processing options

    def layer(self, name: str) -> Layer | None:
        return next((x for x in self.layers if x.name == name), None)

    def shown(self, feature: Feature) -> bool:
        """Whether a line is on screen: neither it nor its layer is hidden."""
        layer = self.layer(feature.layer)
        return layer is not None and layer.visible and not feature.hidden

    def save(self, path: str | Path) -> None:
        path = Path(path)
        data = asdict(self)
        data["format_version"] = FORMAT_VERSION
        base, folders = path.parent.resolve(), {}
        _map_paths(data, lambda p: _relative(p, base, folders))
        # Write beside the target, then swap, so a crash can't truncate a project.
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        version = data.pop("format_version", None)
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported project file version: {version}")
        _map_paths(data, lambda p: _absolute(p, path.parent))
        res = data["results"]
        res["cameras"] = [CameraResult(**c) for c in res["cameras"]]
        res["points"] = {k: PointResult(**v) for k, v in res["points"].items()}
        return cls(
            name=data["name"],
            crs=CoordinateSystem(**data["crs"]),
            photos=[Photo(**p) for p in data["photos"]],
            points=[GroundPoint(**p) for p in data["points"]],
            # Projects from before the setting: the BREAKLINE layer was made for this.
            layers=[Layer(**{"breakline": x["name"] == "BREAKLINE", **x}) for x in data["layers"]],
            features=[Feature(**f) for f in data["features"]],
            products=Products(**data["products"]),
            results=Results(**res),
            settings=data.get("settings", {}),
        )


def _map_paths(data: dict, fn) -> None:
    for photo in data["photos"]:
        photo["path"] = fn(photo["path"])
    for point in data["points"]:
        point["marks"] = {fn(k): v for k, v in point["marks"].items()}
        point["auto"] = [fn(k) for k in point.get("auto", [])]
        point["compare"] = {fn(k): v for k, v in point.get("compare", {}).items()}
    data["products"] = {k: fn(v) for k, v in data["products"].items()}


def _relative(p: str, base: Path, folders: dict[Path, Path]) -> str:
    """Relative when inside the project folder, so the folder can be moved.

    Looking a path up on disk is slow, and every photo and mark has one, so
    each folder is looked up once and kept in `folders`.
    """
    if not p:
        return p
    path = Path(p)
    folder = folders.get(path.parent)
    if folder is None:
        folder = folders[path.parent] = path.parent.resolve()
    try:
        return (folder / path.name).relative_to(base).as_posix()
    except ValueError:
        return str(p)


def _absolute(p: str, base: Path) -> str:
    if not p:
        return p
    return str(Path(p) if Path(p).is_absolute() else (base / p).resolve())
