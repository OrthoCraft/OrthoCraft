import numpy as np
from osgeo import gdal

from photogrammetry.core.raster import write_geotiff
from photogrammetry.pipeline import genfill, mosaic_edit


def test_blend_matches_colour_and_leaves_the_rest_alone():
    base = np.full((120, 120, 4), 255, np.uint8)
    base[..., :3] = 100
    base[50:70, 50:70, :3] = 220  # the ghost to replace
    photo = np.full((120, 120, 3), 130, np.float32)  # the same ground, exposed brighter
    inside = np.zeros((120, 120), bool)
    inside[45:75, 45:75] = True
    out, used = mosaic_edit.blend(base, photo, np.ones_like(inside), inside, 12)
    assert used[inside].all()
    assert np.abs(out[..., :3].astype(int) - 100).max() <= 3
    assert (out[:30] == base[:30]).all()


def test_apply_and_undo_restore_the_file_and_its_overviews(tmp_path):
    path = tmp_path / "orthomosaic.tif"
    image = np.full((512, 640, 4), 255, np.uint8)
    image[..., :3] = 90
    write_geotiff(path, image, 1000.0, 2000.0, 0.1, 6628)
    mosaic = object.__new__(mosaic_edit.Mosaic)
    mosaic.path = path

    window = (101, 57, 200, 150)
    changed = mosaic.read(window)
    changed[..., :3] = 200
    mosaic.apply(mosaic_edit.Patch(window, changed, (0, 0, 0, 0), changed[..., 0] > 0, "a.jpg"))

    def overview():
        ds = gdal.Open(str(path))
        return ds.GetRasterBand(1).GetOverview(1).ReadAsArray()  # quarter size

    assert overview()[30, 40] == 200 and overview()[5, 5] == 90
    assert mosaic.edits() == 1 and mosaic.undo()
    assert (mosaic.read(window)[..., :3] == 90).all() and (overview() == 90).all()
    assert not mosaic.undo()
    mosaic_edit.forget(tmp_path)
    assert not (tmp_path / mosaic_edit.EDITS).exists()


def test_fill_marks_pixels_inside_the_outline():
    inside = mosaic_edit._fill(np.array([[2, 2], [8, 2], [8, 6], [2, 6]], float), (10, 10))
    assert inside.sum() == 6 * 4 and inside[2, 2] and not inside[6, 2]


def test_fill_changes_only_around_the_outline_and_is_recorded(tmp_path, monkeypatch):
    path = tmp_path / "orthomosaic.tif"
    image = np.full((600, 600, 4), 255, np.uint8)
    image[..., :3] = 90
    image[280:320, 280:320, :3] = 250
    write_geotiff(path, image, 1000.0, 2000.0, 0.1, 6628)
    mosaic = object.__new__(mosaic_edit.Mosaic)
    mosaic.path, mosaic.unit, mosaic.epsg = path, 0.3048, 6628
    ds = gdal.Open(str(path))
    mosaic.gt, mosaic.width, mosaic.height = ds.GetGeoTransform(), 600, 600
    ds = None
    real = genfill.inpaint
    flat = lambda picture, mask: np.full(picture.shape, 90, np.float32)
    monkeypatch.setattr(genfill, "inpaint", lambda rgb, hole: real(rgb, hole, flat))

    outline = [(1027, 1973), (1033, 1973), (1033, 1967), (1027, 1967)]
    patch = mosaic.fill(outline)
    mosaic.apply(patch)
    after = mosaic.read((0, 0, 600, 600))
    assert np.abs(after[280:320, 280:320, :3].astype(int) - 90).max() <= 3
    assert (after[:240] == image[:240]).all()
    areas = mosaic.filled()
    assert len(areas) == 1 and areas[0][:, 0].min() < 1027
    assert (tmp_path / mosaic_edit.GENERATED).exists()
    assert mosaic.undo() and not mosaic.filled()
    assert not (tmp_path / mosaic_edit.GENERATED).exists()
    assert (mosaic.read((0, 0, 600, 600)) == image).all()
