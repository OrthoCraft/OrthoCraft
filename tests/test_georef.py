"""Exported files say which coordinate system, height reference and unit they are in."""

import laspy
import numpy as np
import pytest
from osgeo import gdal, ogr, osr

from photogrammetry import __version__
from photogrammetry.core import deliverables, denoise, dxf, georef, linework, report_html, thin
from photogrammetry.core.crs import projected
from photogrammetry.core.options import OrthoOptions
from photogrammetry.core.project import CoordinateSystem, Feature, Project
from photogrammetry.core.raster import Raster
from photogrammetry.pipeline import dense, ortho, outputs

US = 1200 / 3937
HAWAII = projected(6628, "NAVD88", "us-ft")
SYSTEMS = [HAWAII, projected(6628, "NAVD88", "m"), projected(2229),
           projected(2229, "NAVD88"), projected(6628, "Orthometric", "us-ft"), projected(2229, "Ellipsoid height"),
           projected(26905, "EGM2008", "ft"), projected(26905, "EGM2008"),
           projected(26961, "Local / arbitrary", "us-ft")]
METRES = {"m": 1.0, "ft": 0.3048, "us-ft": US}


def _srs(text):
    srs = osr.SpatialReference()
    srs.ImportFromWkt(text)
    return srs


def _heights_in(srs, cs):
    """The vertical part is there, named, and in the project's unit."""
    assert srs.IsCompound()
    assert float(srs.GetAttrValue("VERT_CS|UNIT", 1)) == pytest.approx(METRES[cs.unit], abs=1e-12)
    assert srs.GetLinearUnits() == pytest.approx(METRES[cs.unit], abs=1e-12)


@pytest.mark.parametrize("cs", SYSTEMS, ids=lambda c: f"{c.epsg}-{c.vertical}-{c.unit}")
def test_geotiffs_and_las_agree(tmp_path, cs):
    grid = tmp_path / "dsm.tif"
    ortho._save_grid(grid, np.ones((4, 4)), (5e5, 1e5), 1.0, georef.wkt(cs), -9999)
    data = gdal.Open(str(grid))
    _heights_in(data.GetSpatialRef(), cs)
    assert data.GetRasterBand(1).GetUnitType() == georef.NAMES[cs.unit]
    outputs.save_points(tmp_path, np.ones((3, 3)), 5e5, 1e5, 1.0, False, True, True, georef.wkt(cs))
    for name in ("grid_dsm.las", "grid_dsm.laz"):
        with laspy.open(tmp_path / name) as reader:
            found = _srs(georef.of_las(reader.header))
        _heights_in(found, cs)
        assert found.IsSame(data.GetSpatialRef())
    project = Project(crs=cs)
    assert deliverables._system(data.GetProjection(), project) == "Matches the project"
    assert "no vertical" in deliverables._system(georef.wkt(cs, False), project)
    assert deliverables._system(georef.wkt(projected(6627, "NAVD88", "ft")), project).startswith("Differs")


def test_hawaii_is_not_called_navd88():
    assert georef.vertical_name(HAWAII) == georef.HAWAII
    assert georef.vertical_name(projected(6628)) == "Hawaii Local Orthometric height (OPUS)"
    assert georef.vertical_name(projected(26905, "NAVD88")) == "NAVD88"  # UTM 5 also covers Alaska
    assert _srs(georef.wkt(projected(2229, "NAVD88"))).GetAuthorityCode("VERT_CS") == "6360"
    from photogrammetry.core.project import Results
    page = report_html.render(Project(crs=HAWAII, results=Results(gsd=0.03)))
    assert "NAVD88" not in page


def test_orthometric_is_offered_first_and_by_default():
    from PySide6.QtWidgets import QApplication

    from photogrammetry.core import crs
    from photogrammetry.ui.crs_dialog import CrsPicker

    app = QApplication.instance() or QApplication([])
    assert projected(2229).vertical == "Orthometric" == crs.VERTICAL_DATUMS[0]
    assert georef.vertical_name(projected(2229)) == "Orthometric height"
    assert {"NAVD88", "Ellipsoid height", "EGM2008", "Local / arbitrary"} < set(crs.VERTICAL_DATUMS)
    assert CrsPicker(Project()).vertical.currentText() == "Orthometric"
    assert CrsPicker(Project(), current=HAWAII).vertical.currentText() == "NAVD88"  # a saved choice stays


def test_the_dense_cloud_keeps_it_through_cleaning_and_thinning(tmp_path):
    luck = np.random.default_rng(0)
    points = np.zeros(30000, dense._POINT)
    points["xyz"] = np.column_stack([luck.uniform(0, 3, (30000, 2)), luck.normal(0, 0.002, 30000)])
    ply = tmp_path / "fused.ply"
    ply.write_bytes(b"ply\nelement vertex 30000\nend_header\n" + points.tobytes())
    raw, cloud = tmp_path / "raw.las", tmp_path / "dense.las"
    assert dense._to_las(ply, raw, np.array([1.5e6, 4e5, 300.0]), US, wkt=georef.wkt(HAWAII))
    denoise.clean_las(raw, cloud, "light", US)
    thin.thin_las(cloud, US, 0.05)
    with laspy.open(cloud) as reader:
        found = _srs(georef.of_las(reader.header))
        assert reader.header.point_count > 100
    _heights_in(found, HAWAII)
    assert "PA11" in found.GetName()


def test_a_local_project_claims_nothing(tmp_path):
    assert georef.wkt(CoordinateSystem()) == ""
    outputs.save_points(tmp_path, np.ones((3, 3)), 0, 0, 1.0, False, True, False, "")
    with laspy.open(tmp_path / "grid_dsm.las") as reader:
        assert georef.of_las(reader.header) == ""


@pytest.mark.parametrize("unit, code", (("us-ft", 21), ("ft", 2), ("m", 6)))
def test_both_dxf_kinds_carry_the_projects_unit(tmp_path, unit, code):
    import ezdxf

    outputs.save_dxf(tmp_path / "contours.dxf", [(5.0, np.array([[0, 0], [1, 1.0]]))], 0, 1, unit)
    project = Project(crs=projected(6628, "NAVD88", unit))
    dxf.export_dxf(project, tmp_path / "lines.dxf")
    for name in ("contours.dxf", "lines.dxf"):
        assert ezdxf.readfile(tmp_path / name).header["$INSUNITS"] == code


def test_the_other_ortho_files_survive(tmp_path):
    """Tiles, the plain copy and resampling still work from a mosaic with a vertical part."""
    picture = np.full((512, 512, 3), 120, np.uint8)
    cover = np.ones((512 // ortho.STEP + 1,) * 2, bool)
    path = tmp_path / "orthomosaic.tif"
    # A place on Hawaii island, in the project's feet.
    ortho._save_mosaic(path, picture, cover, (1.5e6, 4e5), 0.5, georef.wkt(HAWAII), lambda f: None)
    outputs.resample(path, 1.0)
    options = OrthoOptions(opaque=True, tiles=True, dtm=True, contour_shp=True, contour_vertices=2)
    outputs.write(options, tmp_path, lambda e, n: (np.tile(0.1 * e, (len(n), 1)) - 1.5e5,
                                                   np.ones((len(n), len(e)), bool)),
                  (1.5e6, 4e5 - 100), (1.5e6 + 100, 4e5), 0.5, georef.wkt(HAWAII), US, "us-ft",
                  lambda f, m: None)
    for name in ("orthomosaic.tif", "orthomosaic_no_transparency.tif", "dtm.tif"):
        _heights_in(gdal.Open(str(tmp_path / name)).GetSpatialRef(), HAWAII)
    assert list((tmp_path / "tiles").rglob("*.png"))
    shapes = ogr.Open(str(tmp_path / "contours.shp"))
    srs = shapes.GetLayer().GetSpatialRef()
    assert not srs.IsCompound() and srs.GetLinearUnits() == pytest.approx(US)
    ortho._save_grid(tmp_path / "ca.tif", np.ones((2, 2)), (6e6, 2e6), 1.0,
                     georef.wkt(projected(2229)), -9999)
    assert Raster(tmp_path / "ca.tif").epsg == 2229  # the vertical part doesn't hide the zone


def test_elevation_sources_follow_the_points(tmp_path):
    f = Feature("CURB", "line", [[k * 10.0, 0.0, 1.0] for k in range(4)],
                sources=["cloud", "surface", "cloud", "line"])
    linework.set_vertex(f, 1, [10.0, 0.0, 9.0], linework.TYPED)
    assert f.typed == [1] and linework.sources(f) == ["cloud", "typed", "cloud", "line"]
    linework.add_point(f, 0, [5.0, 0.0, 1.0], "between")
    assert linework.sources(f) == ["cloud", "between", "typed", "cloud", "line"] and f.typed == [2]
    a, b = linework.break_at(f, 2)
    assert linework.sources(a) == ["cloud", "between", "typed"]
    assert linework.sources(b) == ["typed", "cloud", "line"]
    assert linework.sources(linework.join(a, b, 1.0)) == linework.sources(f)
    assert linework.sources(linework.reverse(f)) == linework.sources(f)[::-1]
    linework.delete_point(f, 0)
    assert linework.sources(f) == ["between", "typed", "cloud", "line"]
    assert set(linework.sources(linework.offset(f, 1, 0, True, 0.01))) == {"offset"}
    assert linework.source_summary(f) == "dense cloud 1, another line 1, between its neighbours 1, typed 1"
    project = Project(crs=HAWAII, features=[f])
    project.layers[0].name = "CURB"
    project.save(tmp_path / "p.pgproj")
    assert Project.load(tmp_path / "p.pgproj").features == [f]
    dxf.export_shapefile(project, tmp_path / "lines.shp")
    shapes = ogr.Open(str(tmp_path / "lines.shp"))
    assert shapes.GetLayer().GetFeature(0).GetField("Heights") == linework.source_summary(f)


def test_lines_from_older_projects_say_so():
    old = Feature(**{"layer": "CURB", "kind": "line", "vertices": [[0, 0, 1.0], [1, 0, 2.0]],
                     "segments": [], "typed": [1]})
    assert linework.sources(old) == ["", "typed"]
    assert linework.source_summary(old) == "typed 1, not recorded 1"


def test_drawing_records_the_source():
    from photogrammetry.ui.state import KIND_LINE, AppState

    state = AppState()
    state.set_tool(KIND_LINE)
    state.add_vertex(0, 0, 1.0, "cloud")
    state.add_vertex(5, 0, 1.0, "line")
    state.undo_vertex()
    state.add_vertex(9, 0, None, "surface")
    state.finish()
    assert linework.sources(state.project.features[0]) == ["cloud", ""]


def test_the_report_names_the_app_version():
    assert __version__ in report_html.render(Project())
