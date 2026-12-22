import csv

import ezdxf
import numpy as np
from pathlib import Path
import pytest
from PIL import Image, ImageFilter

from photogrammetry.core import (crs, dxf, gcp, geotags, model3d, photos, report, report_html,
                                 quality,
                                 sample)
from photogrammetry.core.project import (CameraResult, CoordinateSystem, Feature, GroundPoint, Photo,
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
    project.layer("BUILDING").visible = False
    assert dxf.export_dxf(project, tmp_path / "a.dxf") == {"3d": 2, "2d": 1}
    doc = ezdxf.readfile(tmp_path / "a.dxf")
    assert doc.header["$INSUNITS"] == 21
    assert not doc.audit().errors
    first = doc.modelspace().query("POLYLINE").first
    assert tuple(first.vertices[0].dxf.location) == (6120000.123, 2110000.456, 100.5)
    assert doc.modelspace().query("LWPOLYLINE").first.closed
    assert "BUILDING" not in doc.layers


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
    assert any("<h2>Geolocation</h2><h3>" in x for x in sections)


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
