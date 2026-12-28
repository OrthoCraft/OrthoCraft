import csv

import ezdxf
import numpy as np
from pathlib import Path
import pytest
from PIL import Image, ImageFilter

from photogrammetry.core import (crs, denoise, dxf, gcp, geotags, linework, model3d, photos, pointlod, report,
                                 report_html, quality,
                                 sample)
from photogrammetry.core.project import (CameraResult, CoordinateSystem, Feature, Layer, GroundPoint, Photo,
                                         PointResult, Project)
from photogrammetry.core.raster import Raster


@pytest.fixture(scope="session")
def site(tmp_path_factory):
    return sample.build(tmp_path_factory.mktemp("site"))


def test_catalogue_has_state_plane_and_utm():
    groups = {c.group for c in crs.catalogue()}
    assert groups == {"State Plane", "UTM"}
    ca3 = crs.find(2227)
    assert ca3.unit == "us-ft" and ca3.group == "State Plane"
    assert ca3.covers(-122.0, 37.5) and not ca3.covers(-80.0, 37.5)
    assert crs.find(26910).unit == "m"
    assert crs.find(5070) is None  # Conus Albers is neither


def test_photo_position_units():
    p = Photo("a.jpg", lat=37.5, lon=-122.0, alt=30.48006096)
    feet, metres = crs.projected(2227), crs.projected(26943)
    a, b = crs.photo_position(p, feet), crs.photo_position(p, metres)
    assert a[2] == pytest.approx(100.0, abs=1e-6)
    assert a[0] * 1200 / 3937 == pytest.approx(b[0], abs=1e-3)
    assert crs.photo_position(p, CoordinateSystem()) is None


def test_swapped_coordinates_are_caught():
    cs = crs.projected(2227)
    assert crs.point_area_problem(cs, 6_120_000, 2_110_000) is None
    assert "swapped" in crs.point_area_problem(cs, 2_110_000, 6_120_000)
    assert crs.point_area_problem(CoordinateSystem(), 1, 1) is None


def test_gcp_import(tmp_path):
    f = tmp_path / "pts.csv"
    f.write_text("1,2000.5,6000.25,101.1,AT\n2,2001,6001,102,\n2,1,1,1,\nbad,x,1,1\n")
    pts, problems = gcp.parse(gcp.read_rows(f), gcp.ORDERS[gcp.DEFAULT_ORDER])
    assert (pts[0].n, pts[0].e, pts[0].z, pts[0].description) == (2000.5, 6000.25, 101.1, "AT")
    assert len(pts) == 2 and len(problems) == 2
    # A header overrides the chosen order.
    f.write_text("Point,Easting,Northing,Elevation\nA,6000,2000,100\n")
    pts, _ = gcp.parse(gcp.read_rows(f), gcp.ORDERS[gcp.DEFAULT_ORDER])
    assert (pts[0].e, pts[0].n) == (6000, 2000)


def test_gcp_round_trip(tmp_path):
    project = Project(points=[GroundPoint("A", 6120000.123, 2110000.456, 100.789, description="x, y")])
    gcp.export_pnezd(project, tmp_path / "o.csv")
    assert next(csv.reader(open(tmp_path / "o.csv")))[0] == "A"
    pts, problems = gcp.parse(gcp.read_rows(tmp_path / "o.csv"), gcp.ORDERS[gcp.DEFAULT_ORDER])
    assert not problems and pts[0] == project.points[0]


def test_dxf_keeps_coordinates_and_heights(tmp_path):
    project = Project(features=[
        Feature("CURB", "line", [[6120000.123, 2110000.456, 100.5], [6120010.0, 2110000.0, 101.0]]),
        Feature("CURB", "polygon", [[0.0, 0.0, None], [1.0, 0.0, 5.0], [1.0, 1.0, 5.0]]),
        Feature("SPOT", "point", [[5.0, 6.0, 7.0]]),
        Feature("BUILDING", "line", [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
    ])
    project.layers += [Layer("CURB", "#ff7a1a"), Layer("BUILDING", "#ff4fa3"), Layer("SPOT", "#7dff5a")]
    project.layer("BUILDING").visible = False
    assert dxf.export_dxf(project, tmp_path / "a.dxf") == {"3d": 2, "2d": 1}
    doc = ezdxf.readfile(tmp_path / "a.dxf")
    assert doc.header["$INSUNITS"] == 21
    assert not doc.audit().errors
    first = doc.modelspace().query("POLYLINE").first
    assert tuple(first.vertices[0].dxf.location) == (6120000.123, 2110000.456, 100.5)
    assert doc.modelspace().query("LWPOLYLINE").first.closed
    assert "BUILDING" not in doc.layers


def test_linework_shapes():
    # A quarter circle of radius 10, as an arc: true length, and within tolerance of it.
    mid = 10 * np.cos(np.pi / 4)
    arc = Feature("CURB", "line", [[10.0, 0.0, 1.0], [0.0, 10.0, 3.0]], [[mid, mid, 2.0]])
    assert linework.length(arc, 0.01) == pytest.approx(5 * np.pi, abs=0.01)
    pts, _ = linework.tessellate(arc, 0.01)
    assert np.hypot(pts[:, 0], pts[:, 1]) == pytest.approx(10)
    assert pts[:, 2].min() == 1 and pts[:, 2].max() == 3
    # Offset keeps it an arc: left of a counter-clockwise arc is inward.
    inner = linework.offset(arc, 1.0, -0.25, True, 0.01)
    assert np.hypot(*inner.vertices[0][:2]) == pytest.approx(9)
    assert np.hypot(*inner.segments[0][:2]) == pytest.approx(9)
    assert inner.vertices[1][2] == pytest.approx(2.75)
    assert linework.bulges(arc, 0.01)[0][2] == pytest.approx(np.tan(np.pi / 8))
    # A fitted curve through points on a circle stays close to the circle.
    angles = np.linspace(0, np.pi / 2, 6)
    curve = Feature("CURB", "line", [[20 * np.cos(a), 20 * np.sin(a), 0.0] for a in angles],
                    ["curve"] * 5)
    pts, _ = linework.tessellate(curve, 0.01)
    assert abs(np.hypot(pts[:, 0], pts[:, 1]) - 20).max() < 0.06
    # A curve leaves a straight piece without a kink.
    mixed = Feature("CURB", "line", [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [18.0, 4.0, 0.0]],
                    [None, "curve"])
    pts, marks = linework.tessellate(mixed, 0.001)
    step = pts[marks[1] + 1] - pts[marks[1]]
    assert abs(step[1] / step[0]) < 0.05


def test_linework_editing():
    f = Feature("CURB", "line", [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
                [None, "curve"], [2])
    assert linework.add_point(f, 0, [5.0, 0.0, 0.0]) == 1
    assert f.segments == [None, None, "curve"] and f.typed == [3]
    a, b = linework.break_at(f, 2)
    assert len(a.vertices) == 3 and b.segments == ["curve"] and b.typed == [1]
    again = linework.join(a, linework.reverse(b), 0.1)
    assert [v[:2] for v in again.vertices] == [v[:2] for v in f.vertices]
    assert again.segments == f.segments and again.typed == f.typed
    assert linework.delete_point(f, 1) and f.segments == [None, "curve"] and f.typed == [2]


def test_linework_export_layer_choices(tmp_path):
    arc = [[[7.0, 7.0, 2.0]]]
    project = Project(features=[
        Feature("CURB", "line", [[10.0, 0.0, 1.0], [0.0, 10.0, 3.0]], *arc),
        Feature("BUILDING", "line", [[10.0, 0.0, 1.0], [0.0, 10.0, 3.0]], *arc),
        Feature("SPOT", "point", [[5.0, 6.0, 7.0]])])
    project.layers += [Layer("CURB", "#ff7a1a"), Layer("BUILDING", "#ff4fa3"), Layer("SPOT", "#7dff5a")]
    project.layer("BUILDING").elevations = False
    project.layer("SPOT").export = False
    assert dxf.export_dxf(project, tmp_path / "a.dxf") == {"3d": 1, "2d": 1}
    doc = ezdxf.readfile(tmp_path / "a.dxf")
    assert len(doc.modelspace().query("POLYLINE").first.vertices) > 10
    assert abs(doc.modelspace().query("LWPOLYLINE").first.get_points("b")[0][0]) > 0.3
    assert not doc.modelspace().query("POINT")
    assert dxf.export_shapefile(project, tmp_path / "a.shp") == {"3d": 1, "2d": 1}
    project.save(tmp_path / "p.pgproj")
    assert Project.load(tmp_path / "p.pgproj").features == project.features


def test_noise_filter_drops_floating_clumps(tmp_path):
    rng = np.random.default_rng(0)
    roof = np.column_stack([rng.uniform(0, 20, (40000, 2)), rng.normal(5, 0.02, 40000)])
    clump = rng.normal([10, 10, 6.5], 0.15, (150, 3))  # a false patch above the roof
    stray = rng.uniform([0, 0, 10], [20, 20, 40], (50, 3))
    keep = denoise.keep_mask(np.vstack([roof, clump, stray]).astype(np.float32), "medium")
    assert keep[:40000].mean() > 0.995
    assert not keep[40000:].any()


def test_level_of_detail_tiles():
    rng = np.random.default_rng(1)
    xyz = (rng.random((50_000, 3)) * [1000, 500, 10]).astype(np.float32)
    order, tiles = pointlod.build(xyz, tile=4000)
    assert sorted(order) == list(range(len(xyz))) and np.diff(tiles.start).max() <= 4000
    xyz = xyz[order]
    # A sample of a tile spreads over all of it.
    part = xyz[tiles.start[0]:tiles.ends(0)[0]]
    assert np.ptp(part[:, 0]) > 0.8 * (tiles.high[0, 0] - tiles.low[0, 0])
    down, right, up = np.array([0, 0, -1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    far = pointlod.choose(tiles, (500, 250, 5000), right, up, down, 1000, 1000, 800, 1e9, 1.0)
    near = pointlod.choose(tiles, (100, 100, 60), right, up, down, 1000, 1000, 800, 1e9, 1.0)
    assert near.max() == len(pointlod.LEVELS) and near.min() == 1  # out of view: the sample only
    few = pointlod.choose(tiles, (500, 250, 800), right, up, down, 1000, 1000, 800, 5000, 9.0)
    drawn = sum(tiles.ends(i)[n - 1] - tiles.start[i] for i, n in enumerate(few))
    assert drawn < 10_000 and far.max() < len(pointlod.LEVELS) + 1


def test_report_statistics():
    project = Project(points=[GroundPoint("A", 0, 0, 0), GroundPoint("B", 10, 0, 0)])
    project.results.points = {"A": PointResult([0.3, 0, -0.1]), "B": PointResult([10.1, 0, 0.1])}
    s = report.axis_stats([x.error for x in report.point_rows(project, "control")])
    assert s.mean == pytest.approx([0.2, 0, 0])
    assert s.sigma == pytest.approx([0.1, 0, 0.1])
    assert s.rms == pytest.approx([np.sqrt(0.05), 0, 0.1])
    project.results.cameras = [
        CameraResult("1", True, [0.1, 0, 0], [0, 0, 0], acc_h=0.1, acc_v=0.1),
        CameraResult("2", True, [0.25, 0, 0], [0, 0, 0], acc_h=0.1, acc_v=0.1),
        CameraResult("3", False, [9, 9, 9], None)]
    assert report.relative_variance(project)[:, 0] == pytest.approx([50, 50, 100])
    _, pct = report.geolocation_variance(project)
    assert pct.sum(0) == pytest.approx([100, 100, 100])
    assert any(c.title == "Check points" and c.status == report.WARN
               for c in report.quality_checks(project))


def test_sample_project(site, tmp_path):
    project = Project.load(site)
    ortho, dsm = Raster(project.products.orthomosaic), Raster(project.products.dsm)
    assert ortho.epsg == 2227 and not ortho.is_elevation and dsm.is_elevation
    # The black and white target is where the survey says it is.
    p = project.points[0]
    rgba, extent = ortho.read_rgba(64, (p.e - 2, p.n - 2, p.e + 2, p.n + 2))
    assert extent == pytest.approx((p.e - 2, p.n - 2, p.e + 2, p.n + 2))
    assert rgba[2, 12, 0] == 245 and rgba[2, 2, 0] == 15
    assert dsm.sample(p.e, p.n) == pytest.approx(p.z, abs=0.01)
    assert dsm.sample(p.e - 1000, p.n) is None
    # Reading a photo back gives the position the project stored.
    read = photos.read_photo(project.photos[0].path)
    assert read.lat == pytest.approx(project.photos[0].lat, abs=1e-7)
    assert read.lon == pytest.approx(project.photos[0].lon, abs=1e-7)
    project.save(tmp_path / "copy.pgproj")
    assert Project.load(tmp_path / "copy.pgproj") == project


def test_models_are_georeferenced(site):
    project = Project.load(site)
    dsm = Raster(project.products.dsm)
    for path, is_mesh in ((project.products.point_cloud, False), (project.products.mesh, True)):
        m = model3d.load(path)
        assert m.is_mesh == is_mesh and m.rgb
        x, y, z = np.asarray(m.data.points[len(m.data.points) // 3], float) + m.origin
        assert dsm.sample(x, y) == pytest.approx(z, abs=1.0)


def test_report_html(site):
    html = report_html.render(Project.load(site))
    for heading in ("Quality check", "Preview", "Image calibration details", "Initial image positions",
                    "Computed image positions", "uncertainties", "Camera overlap",
                    "Ground control points", "Check points", "Relative geolocation variance"):
        assert heading in html
    assert "Simulated data" in html
    assert "no results" in report_html.render(Project())


def test_pdf_sections_lose_nothing(site):
    from photogrammetry.ui.report_page import split_sections

    html = report_html.render(Project.load(site))
    head, _, body = html.partition("<body>")
    sections = split_sections(html)
    assert "".join(x.partition("<body>")[2].removesuffix("</body></html>") for x in sections) \
        == body.removesuffix("</body></html>")
    # "Geolocation" has no text of its own, so it travels with the next heading.
    both = [x for x in sections if "alt='Geolocation'" in x]
    assert len(both) == 1 and "alt='Ground control points'" in both[0]


def test_project_unit_can_differ_from_the_zone():
    # Hawaii zone 1 is registered only in metres but surveyed in US survey feet.
    photo = Photo("a.jpg", lat=19.974177665, lon=-155.220904571, alt=236.96)
    metres, feet = crs.projected(26961), crs.projected(26961, unit="us-ft")
    a, b = crs.photo_position(photo, metres), crs.photo_position(photo, feet)
    assert a[0] == pytest.approx(529211, abs=1)
    assert b[:2] == pytest.approx((a[0] * 3937 / 1200, a[1] * 3937 / 1200))
    assert crs.to_lonlat(feet, *b[:2]) == pytest.approx((photo.lon, photo.lat))
    assert crs.point_area_problem(feet, *b[:2]) is None
    assert crs.utm_epsg(-155.22, 19.97) == 32605 and crs.utm_epsg(151.2, -33.9) == 32756


def test_geotag_files(tmp_path):
    shots = [Photo(str(tmp_path / f"DJI_20250916_{i:04d}.JPG")) for i in (1, 2)]
    mrk = tmp_path / "flight.MRK"
    mrk.write_text("1\t259193.2\t[2384]\t -452,N\t -332,E\t 263,V\t19.97417766,Lat\t"
                   "-155.22090457,Lon\t236.960,Ellh\t0.009417, 0.009113, 0.024926\t50,Q\n")
    tags, problems = geotags.read(mrk, shots)
    tag = tags[shots[0].path]
    assert (tag.lat, tag.lon, tag.alt, tag.acc_h, tag.acc_v) == (
        19.97417766, -155.22090457, 236.96, 0.009417, 0.024926)
    assert len(tags) == 1 and not problems

    ppk = tmp_path / "ppk.csv"
    ppk.write_text("Image,Latitude,Longitude,Height\nDJI_20250916_0002.JPG,19.9,-155.2,230\n"
                   "other.jpg,1,2,3\n")
    tags, problems = geotags.read(ppk, shots)
    assert tags[shots[1].path].alt == 230 and len(problems) == 1

    shots[0].lat, shots[0].lon, shots[0].alt = 19.5, -155.5, 100.0
    geotags.write(tmp_path / "out.csv", shots)
    tags, problems = geotags.read(tmp_path / "out.csv", shots)
    assert not problems and tags[shots[0].path].lat == 19.5


def test_quality_flags_a_blurred_photo_among_sharp_ones(tmp_path):
    rng = np.random.default_rng(1)
    sharp = Image.fromarray(rng.integers(40, 200, (1024, 1024), np.uint8))
    paths = []
    for i in range(5):
        image = sharp.filter(ImageFilter.GaussianBlur(3)) if i == 2 else sharp
        paths.append(tmp_path / f"{i}.png")
        image.save(paths[-1])
    assert quality.judge([quality.measure(p) for p in paths]) == ["OK", "OK", "Soft", "OK", "OK"]
    Image.new("L", (600, 600), 255).save(paths[0])
    assert "Bright" in quality.judge([quality.measure(paths[0])])[0]


def test_relink_finds_moved_photos(tmp_path):
    (tmp_path / "new" / "flight").mkdir(parents=True)
    (tmp_path / "new" / "flight" / "a.jpg").write_bytes(b"x")
    shots = [Photo(str(tmp_path / "old" / "flight" / "a.jpg")),
             Photo(str(tmp_path / "old" / "flight" / "b.jpg"))]
    point = GroundPoint("1", 0, 0, 0, marks={shots[0].path: [1, 2]})
    assert photos.relink(shots, [point], tmp_path / "new") == (1, 1)
    assert Path(shots[0].path).is_file() and point.marks == {shots[0].path: [1, 2]}


def test_predictor_places_a_point_and_learns_from_a_mark():
    from photogrammetry.core import crs
    from photogrammetry.core.predict import Predictor
    from photogrammetry.core.project import Project

    cs = crs.projected(32605, unit="m")
    e, n = crs.from_lonlat(cs, -155.22, 19.97)
    shot = Photo("a.jpg", lat=19.97, lon=-155.22, alt=200.0, rel_alt=100.0, yaw=0.0, pitch=-90.0,
                 width=8000, height=6000, focal_35=35.0)
    under = GroundPoint("1", e, n, 100.0)
    north = GroundPoint("2", e, n + 10, 100.0)
    project = Project(name="t", crs=cs, photos=[shot], points=[under, north])
    predictor = Predictor(project)
    assert predictor.pixel(shot, under) == pytest.approx((4000, 3000), abs=2)
    u, v = predictor.pixel(shot, north)
    assert abs(u - 4000) < 40 and v < 2300  # north is towards the top
    under.marks[shot.path] = [4200, 3000]
    assert Predictor(project).pixel(shot, under)[0] == pytest.approx(4200, abs=40)


def test_a_wrong_mark_is_questioned():
    from photogrammetry.core import crs
    from photogrammetry.core.predict import Predictor
    from photogrammetry.core.project import Project

    cs = crs.projected(32605, unit="m")
    e, n = crs.from_lonlat(cs, -155.22, 19.97)
    shots = [Photo(f"{i}.jpg", lat=19.97, lon=-155.22, alt=200.0, rel_alt=100.0, yaw=0.0,
                   pitch=-90.0, width=8000, height=6000, focal_35=35.0) for i in range(3)]
    point = GroundPoint("1", e, n, 100.0, marks={s.path: [4000, 3000] for s in shots})
    project = Project(name="t", crs=cs, photos=shots, points=[point])
    assert max(Predictor(project).disagreement(project).values()) < 0.1
    point.marks["2.jpg"] = [4400, 3000]  # about 4.5 m away on the ground
    apart = Predictor(project).disagreement(project)
    assert apart["1", "2.jpg"] > 3 and apart["1", "0.jpg"] < 0.75


def test_adjustment_recovers_block_and_gps_shift():
    import numpy as np
    from scipy.spatial.transform import Rotation

    from photogrammetry.core import adjust as ba

    rng = np.random.default_rng(1)
    lens = np.array([[1000, 1000, 500, 400, -0.05, 0.01, 0, 0.0]])
    C = np.array([(x, y, 100.0) for y in (0, 40) for x in range(0, 100, 20)], float)
    down = np.diag([1.0, -1.0, -1.0])
    R = np.array([Rotation.from_rotvec(rng.normal(0, 0.02, 3)).as_matrix() @ down for _ in C])
    X = np.column_stack([rng.uniform(-20, 100, 400), rng.uniform(-20, 60, 400), rng.uniform(-5, 5, 400)])
    cam = np.repeat(np.arange(len(C)), len(X))
    point = np.tile(np.arange(len(X)), len(C))
    uv, _ = ba.see(R[cam], C[cam], lens[np.zeros(len(cam), int)], X[point])
    inside = (uv[:, 0] > 0) & (uv[:, 0] < 1000) & (uv[:, 1] > 0) & (uv[:, 1] < 800)
    cam, point, uv = cam[inside], point[inside], uv[inside] + rng.normal(0, 0.3, (inside.sum(), 2))

    shift = np.array([3.0, -4.0, 16.0])  # GPS positions against the ground truth
    control = np.arange(5)
    start = ba.Block(R, C + rng.normal(0, 0.5, C.shape), np.zeros(len(C), int),
                     lens + [5, 5, 3, -3, 0, 0, 0, 0], X + rng.normal(0, 0.5, X.shape), cam, point, uv,
                     np.full(len(cam), 0.3), C + shift, np.full(C.shape, 0.05), np.zeros(3),
                     np.full(3, 50.0), control, X[control], np.full((5, 3), 0.01))
    found, spread = ba.adjust(start, np.array([[500, 400]]))
    # Straight-down photos leave the lens centre and camera position hard to tell
    # apart, so judge the ground, and the cameras against each other.
    error = found.C - C
    assert np.abs(error - error.mean(0)).max() < 0.1
    assert np.abs(found.shift - shift).max() < 0.5
    seen = np.bincount(point, minlength=len(X)) >= 4
    assert np.median(np.abs(found.X - X)[seen]) < 0.05
    assert spread.shape == (len(C), 6)

    # One wrong mark stands out from the others.
    seen = np.arange(len(C))
    marks, _ = ba.see(R, C, lens[np.zeros(len(C), int)], np.tile(X[0], (len(C), 1)))
    marks[3] += (30, 0)
    at, miss = ba.triangulate(R, C, lens[np.zeros(len(seen), int)], marks)
    assert miss.argmax() == 3 and miss[3] > 20 and np.delete(miss, 3).max() < 6


def test_calibration_options_save_and_choose_pairs(tmp_path):
    from photogrammetry.core import crs
    from photogrammetry.core.options import CalibrationOptions
    from photogrammetry.core.project import Photo, Project
    from photogrammetry.pipeline.align import _pairs

    project = Project(crs=crs.projected(26910))
    for i in range(12):  # two lines of six
        project.photos.append(Photo(f"p{i:02d}.jpg", 37.0 + 0.0005 * (i // 6), -122.0 + 0.0003 * (i % 6),
                                    timestamp=f"{i:02d}", width=100, height=80))
    names = [p.path for p in project.photos]

    CalibrationOptions(image_scale=0.25, template="custom",
                       use_triangulation=False, use_points=False, time_neighbours=1).store(project)
    path = tmp_path / "a.pgproj"
    project.save(path)
    loaded = CalibrationOptions.of(Project.load(path))
    assert (loaded.image_scale, loaded.template, loaded.time_neighbours) == (0.25, "custom", 1)
    assert len(_pairs(project, project.photos, names, loaded)) == 11  # each with the next
    assert len(_pairs(project, project.photos, names, CalibrationOptions())) == 66  # small: all


def test_changed_settings_preflight_and_intersections():
    from dataclasses import asdict

    import numpy as np

    from photogrammetry.core import preflight
    from photogrammetry.core.options import CalibrationOptions, changed_since
    from photogrammetry.core.project import GroundPoint, Photo, Project
    from photogrammetry.pipeline.itps import lines_crossing

    project = Project()
    assert changed_since(project) == ""  # nothing to compare with yet
    project.results.options = asdict(CalibrationOptions())
    for change, needs in (({"ortho_preview": False}, ""), ({"time_neighbours": 9}, ""),
                          ({"internal": "prior"}, "optimize"), ({"pipeline": "accurate"}, "optimize"),
                          ({"image_scale": 0.5}, "run")):
        CalibrationOptions(**change).store(project)
        assert changed_since(project) == needs, change

    project.photos = [Photo(f"missing{i}.jpg") for i in range(3)]
    project.points = [GroundPoint("101", 0, 0, 0, marks={"missing0.jpg": [1, 1]})]
    text = " ".join(preflight.warnings(project))
    assert "can't be found" in text and "Only 0 control" in text and "only one photo: 101" in text

    picture = np.full((200, 200), 60.0, np.float32)
    picture[70:74, 10:190] = 220  # a painted cross
    picture[10:190, 71:75] = 220
    found = lines_crossing(picture)
    assert any(abs(x - 72.5) < 5 and abs(y - 71.5) < 5 for x, y, _ in found), found


def test_ortho_surface_follows_scattered_points():
    from photogrammetry.pipeline import ortho

    xy = np.random.default_rng(0).uniform(-50, 50, (4000, 2))
    z = 10 + 0.1 * xy[:, 0] - 0.05 * xy[:, 1]
    z[:5] += 30  # mismatches must not leave spikes
    surface = ortho._Surface(np.column_stack([xy, z]))
    east = north = np.array([-20.0, 0.0, 20.0])
    ground, trusted = surface.at(east, north)
    E, N = np.meshgrid(east, north)
    assert trusted.all()
    assert np.abs(ground - (10 + 0.1 * E - 0.05 * N)).max() < 0.5
    step = ortho.STEP
    nodes = np.array([[0.0, step], [0.0, step]])
    assert np.allclose(ortho._stretch(nodes)[0], np.arange(step) + 0.5)


def test_color_correction_keeps_the_original_and_evens_light(tmp_path):
    from photogrammetry.core import tone
    from photogrammetry.core.raster import Raster, write_geotiff

    image = np.zeros((300, 400, 3), np.uint8)
    image[:, :200], image[:, 200:] = 90, 150
    source, target = tmp_path / "ortho.tif", tmp_path / "ortho_color.tif"
    write_geotiff(source, image, 1000.0, 2000.0, 0.5, None)
    before = source.read_bytes()
    rgba, extent = Raster(source).read_rgba(400)
    lighting = tone.Lighting(rgba, extent)
    settings = tone.Adjustments(even=True, strength=100, saturation=20)
    tone.export(source, target, settings, lighting, lambda f, m: None)
    out, _ = Raster(target).read_rgba(400)
    assert int(out[150, 300, 0]) - int(out[150, 100, 0]) < 40  # was 60
    assert source.read_bytes() == before
    assert tone.adjust(rgba, extent, tone.Adjustments(), lighting) is rgba
    with pytest.raises(ValueError):
        tone.export(source, source, settings, lighting, lambda f, m: None)


def test_auto_mark_finds_a_shifted_spot_near_the_prediction():
    from scipy import ndimage

    from photogrammetry.pipeline import automark

    rng = np.random.default_rng(3)
    ground = ndimage.gaussian_filter(rng.random((400, 400)) * 255, 2).astype(np.float32)
    mark = np.array([200.0, 200.0])
    pattern = automark._sample(ground, mark + automark._grid(automark.HALF))
    window = automark._grid(automark.HALF + automark.REACH)
    likeness, shift = automark._match(automark._sample(ground, mark + (-3.3, 2.6) + window), pattern)
    assert likeness > 0.95 and np.allclose(shift, (3.3, -2.6), atol=0.2)
    # Too far from where calibration puts it, or nothing to see: no mark.
    assert automark._match(automark._sample(ground, mark + (-20, 0) + window), pattern) is None
    flat = np.full_like(ground, 128)
    assert automark._match(automark._sample(flat, mark + window), flat[:61, :61]) is None


def test_log_survives_reopening_and_exports(tmp_path):
    from photogrammetry.core import log as log_mod
    from photogrammetry.core.project import Project

    path = tmp_path / "Site.pgproj"
    log = log_mod.Log(path)
    log.add(log_mod.INFO, "Calibration started.", opens="Calibration")
    log.add(log_mod.WARNING, "A | B")
    with open(log.path, "a", encoding="utf-8") as out:
        out.write('{"at": "2026')  # cut off by a crash
    again = log_mod.Log(path)
    assert [e.kind for e in again.entries] == [log_mod.INFO, log_mod.WARNING]
    again.path.write_text("\n".join(again.path.read_text().splitlines()[:2]) + "\n")
    again.close_unfinished()
    assert again.entries[-1].kind == log_mod.ERROR and "did not finish" in again.entries[-1].message
    again.close_unfinished()
    assert len(again.entries) == 3
    text = again.export(Project(name="Site"))
    assert text.startswith("# Site Log") and "A \\| B" in text and "**Errors:** 1" in text
    why = log_mod.explain("Orthomosaic", MemoryError("Unable to allocate 4 GiB"))
    assert "ran out of RAM" in why


def test_calibration_methods_check_the_photos():
    from photogrammetry.core.preflight import method_problem
    from photogrammetry.core.project import Photo, Project

    def project(method, photos):
        out = Project(photos=photos)
        out.settings["calibration"] = {"pipeline": method}
        return out

    def photo(**values):
        return Photo(**{"path": "a.jpg", "lat": 19.6, "lon": -155.9, "yaw": 0.0, "pitch": -90.0,
                        "roll": 0.0, **values})

    good = [photo() for _ in range(20)]
    for method in ("standard", "alternative", "accurate"):
        assert not method_problem(project(method, good))
    assert not method_problem(project("alternative", good[:19] + [photo(pitch=-45.0)]))  # 5%
    assert "tilted" in method_problem(project("alternative", good[:18] + [photo(pitch=-45.0)] * 2))
    assert "75%" in method_problem(project("alternative", good[:14] + [photo(lat=None)] * 6))
    assert "angles" in method_problem(project("accurate", good[:19] + [photo(yaw=None)]))


def test_gpu_sharpening_matches_the_processor(monkeypatch):
    from scipy import ndimage

    from photogrammetry.pipeline import refine

    if refine._gpu is None:
        pytest.skip("no GPU code on this computer")
    random = np.random.default_rng(1)
    image = ndimage.gaussian_filter(random.uniform(0, 255, (240, 320)), 1.5).astype(np.uint8)
    offsets = np.stack(np.meshgrid(np.arange(-10, 11), np.arange(-10, 11)), axis=-1).reshape(-1, 2) * 1.0
    centres = random.uniform(30, 200, (300, 2))
    patterns = refine._normal(refine._sample(image, centres[:, None, :] + offsets[None]))[0]
    start = centres + random.uniform(-1.5, 1.5, centres.shape)
    shape = np.repeat(np.eye(2)[None], len(start), 0)
    shift, alike = refine._align(image, patterns, start, shape, offsets)
    monkeypatch.setattr(refine, "_gpu", None)
    slow_shift, slow_alike = refine._align(image, patterns, start, shape, offsets)
    np.testing.assert_allclose(shift, slow_shift, atol=1e-3)
    np.testing.assert_allclose(alike, slow_alike, atol=1e-4)


def test_snap_prefers_an_end_then_the_nearest_spot():
    import numpy as np
    from photogrammetry.core import linework

    def pair(rows):
        world = np.array(rows, float)
        return np.c_[world[:, :2], np.ones(len(world))], world

    line = pair([[0, 0, 5], [100, 0, 15]])
    assert linework.snap_to([(line, line)], (6, 3)) == ("end", [0.0, 0.0, 5.0])
    assert linework.snap_to([(line, line)], (50, 4)) == ("near", [50.0, 0.0, 10.0])
    assert linework.snap_to([(line, line)], (50, 30)) is None


def test_selecting_several_lines():
    from photogrammetry.core.project import KIND_LINE, Feature
    from photogrammetry.ui.state import AppState

    state = AppState()
    name = state.project.layers[0].name
    state.project.features = [Feature(name, KIND_LINE, [[k, 0, 0], [k, 1, 0]]) for k in range(3)]
    state.select(0)
    state.toggle(2)
    assert state.selection == [0, 2] and state.selected == 2
    state.delete_selected()
    assert len(state.project.features) == 1 and not state.selection
    state.undo()
    assert len(state.project.features) == 3


def test_dense_cloud_report_figures(tmp_path):
    import laspy
    import numpy as np
    from photogrammetry.core import densereport
    from photogrammetry.core.project import ROLE_CHECK, GroundPoint, Project

    x, y = np.meshgrid(np.arange(0, 20, 0.05), np.arange(0, 10, 0.05))
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales = [0.001] * 3
    cloud = laspy.LasData(header)
    cloud.x, cloud.y, cloud.z = x.ravel(), y.ravel(), np.full(x.size, 3.0)
    cloud.write(tmp_path / "dense.las")
    project = Project()
    project.crs.unit = "m"
    project.products.dense = str(tmp_path / "dense.las")
    project.points = [GroundPoint("a", e=5, n=5, z=2.9, role=ROLE_CHECK),
                      GroundPoint("b", e=90, n=90, z=1.0, role=ROLE_CHECK)]
    report = densereport.read(project)
    assert report.points == x.size and abs(report.area - 200) < 15
    rows = densereport.height_rows(project, report)
    assert abs(rows[0][2] - 0.1) < 1e-3 and rows[1][1] is None
    assert densereport.rms(rows, ROLE_CHECK)[0] == 1
    assert densereport.read(project).heights == report.heights  # from the file kept beside it


def test_openmvs_points_with_photo_lists(tmp_path):
    import io
    import struct

    import numpy as np

    from photogrammetry.pipeline import dense, openmvs

    body = b""
    for k, views in enumerate((2, 0, 5)):  # each point's lists are a different length
        body += struct.pack("<3f3B", k, 2 * k, 3 * k, 10 + k, 20, 30)
        body += struct.pack(f"<B{views}I", views, *range(views))
        body += struct.pack(f"<B{views}f", views, *[1.0] * views)
    ply = tmp_path / "a.ply"
    ply.write_bytes(b"ply\nelement vertex 3\nend_header\n" + body)
    sink = io.BytesIO()
    assert openmvs.append_points(ply, sink, dense._POINT) == 3
    got = np.frombuffer(sink.getvalue(), dense._POINT)
    assert got["xyz"].tolist() == [[0, 0, 0], [1, 2, 3], [2, 4, 6]]
    assert got["rgb"][:, 0].tolist() == [10, 11, 12]


def test_cloud_from_before_the_engine_choice_is_not_out_of_date():
    from dataclasses import asdict

    from photogrammetry.core.options import DenseOptions, dense_changed
    from photogrammetry.core.project import Project

    project = Project()
    used = asdict(DenseOptions())
    del used["engine"]
    project.settings["dense_used"] = used
    assert not dense_changed(project)
    project.settings["dense_used"] = asdict(DenseOptions(engine="colmap"))
    assert dense_changed(project)


def test_blocks_tile_the_site_and_stay_small():
    import numpy as np

    from photogrammetry.pipeline import openmvs

    # A 400 x 200 m site flown in a grid; each photo sees the ground within 30 m.
    rng = np.random.default_rng(1)
    ties = rng.uniform((0, 0), (400, 200), (20_000, 2))
    centres = np.array([(x, y) for x in range(10, 400, 20) for y in range(10, 200, 20)], float)
    sees = [np.flatnonzero(np.all(np.abs(ties - c) < 30, axis=1)) for c in centres]
    cam = np.repeat(np.arange(len(centres)), [len(v) for v in sees])
    blocks = openmvs.plan_blocks(ties, cam, np.concatenate(sees), centres, limit=60)

    assert len(blocks) > 1 and max(len(p) for _, p in blocks) <= 60
    somewhere = rng.uniform((-50, -50), (450, 250), (5000, 2))
    held = sum(((somewhere[:, 0] >= w) & (somewhere[:, 0] < e)
                & (somewhere[:, 1] >= s) & (somewhere[:, 1] < n)).astype(int)
               for (w, e, s, n), _ in blocks)
    assert (held == 1).all()
    assert len(set(np.concatenate([p for _, p in blocks]))) == len(centres)


def test_openmvs_progress_from_its_log():
    from photogrammetry.pipeline import openmvs

    log = "Preparing images for dense reconstruction completed: 4 images (5ms)\n"
    depth = "Depth-map for image   1 estimated using  5 images: 10x10 (1ms)\n"
    filtered = "Depth map   1 filtered using 8 other images: 1/9 depths discarded (1ms)\n"
    steps = [log + depth * 2, log + depth * 4, log + depth * 8, log + depth * 12,
             log + depth * 12 + filtered * 2, log + depth * 12 + filtered * 4,
             log + "Depth-maps fused and filtered: 4 depth-maps"]
    read = [openmvs.log_progress(text, 3) for text in steps]
    assert [share for share, _ in read] == sorted(share for share, _ in read)
    assert [doing for _, doing in read] == [
        "measuring depth", "measuring depth", "cross-checking depth", "cross-checking depth",
        "filtering depth", "joining the depth maps", "saving points"]
    assert openmvs.log_progress("", 3) == (0.0, "")
    assert openmvs.log_progress(log + depth * 4, 1)[1] == "measuring depth"


def test_smooth_colors_evens_out_speckle():
    rng = np.random.default_rng(1)
    xyz = np.c_[rng.uniform(0, 50, (20000, 2)), np.zeros(20000)].astype(np.float32)
    rgb = np.where(rng.random(20000)[:, None] < 0.5, 60, 180).repeat(3, axis=1).astype(np.uint8)
    order, tiles = pointlod.build(xyz, tile=4000)
    xyz, rgb = xyz[order], rgb[order]
    smooth = pointlod.smooth_colors(xyz, rgb, tiles)
    assert smooth.shape == rgb.shape and smooth.std() < rgb.std() * 0.6
    assert abs(smooth.mean() - rgb.mean()) < 3
    flat = np.full_like(rgb, 90)
    assert (pointlod.smooth_colors(xyz, flat, tiles) == 90).all()


def test_blank_points_take_their_neighbours_colour():
    xyz = np.random.default_rng(1).uniform(0, 50, (20000, 3)).astype(np.float32)
    xyz[:, 2] = 0
    order, tiles = pointlod.build(xyz, tile=4000)
    xyz = xyz[order]
    rgb = np.full((20000, 3), 90, np.uint8)
    rgb[np.abs(xyz[:, 0] - 25) < 0.3] = 255  # a white line with no real colour
    pointlod.fill_blank(xyz, rgb, tiles)
    assert (rgb == 90).all()
    white = np.full((20000, 3), 255, np.uint8)
    pointlod.fill_blank(xyz, white, tiles)
    assert (white == 255).all()


def test_points_drawn_in_part_are_drawn_wider():
    xyz = np.random.default_rng(1).uniform(0, 50, (20000, 3)).astype(np.float32)
    xyz[:, 2] = 0
    order, tiles = pointlod.build(xyz, tile=30000)
    spacing = pointlod.spacings(xyz[order], tiles)
    assert 0.25 < spacing[0] < 0.45
    every = pointlod.diameters(tiles, spacing, np.array([len(pointlod.LEVELS)]))
    some = pointlod.diameters(tiles, spacing, np.array([1]))
    assert np.isclose(every[0], pointlod.SPREAD * spacing[0])
    assert np.isclose(some[0] / every[0], np.sqrt(32), rtol=0.05)


def test_a_bad_click_and_a_bad_survey_value_are_named():
    from photogrammetry.core import report
    from photogrammetry.core.project import GroundPoint, PointResult, Project, Results

    project = Project()
    project.points = [GroundPoint(str(i), 100.0 * i, 0.0, 10.0) for i in range(8)]
    results = {p.name: PointResult([p.e + 0.02, p.n, p.z + 0.03], 3, 0.6,
                                   {"a.jpg": 0.5, "b.jpg": 0.6, "c.jpg": 0.7})
               for p in project.points}
    results["2"].marks["b.jpg"] = 15.0
    results["5"].computed[2] += 1.0
    project.results = Results(points=results, gsd=0.05)
    found = report.suspects(project)
    assert len(found) == 2
    assert any("Point 2" in t and "b.jpg" in t for t in found)
    assert any("Point 5" in t and "height" in t for t in found)


def test_photo_heights_are_taken_off_the_geoid_when_asked():
    import pytest

    from photogrammetry.core import crs
    from photogrammetry.core.project import Photo

    if not crs.GEOID_FILE.is_file():
        pytest.skip("the GEOID12B grid isn't here")
    system = crs.projected(26961, "NAVD88", "us-ft")
    photo = Photo("a.jpg", lat=19.6094, lon=-155.9645, alt=172.7)
    plain = crs.photo_position(photo, system)
    system.geoid = crs.GEOID
    level = crs.photo_position(photo, system)
    assert plain[:2] == level[:2]
    assert abs((plain[2] - level[2]) * 0.3048006096 - 20.032) < 0.01
