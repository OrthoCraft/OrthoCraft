from photogrammetry.core import lenses, share
from photogrammetry.core.project import CameraResult, Photo, Project


def _photo(**given):
    return Photo("a.jpg", camera="DJI ZenmuseP1", width=8192, height=5460, **given)


def test_the_sensor_list_gives_a_focal_length_when_the_photo_has_none(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(lenses, "_cameras", lambda: {})
    monkeypatch.setattr(lenses, "KNOWN_FOCAL", {})
    assert lenses.sensor_width("DJI ZenmuseP1") == 35.9
    assert abs(lenses.starting(_photo(focal_mm=35.9))[0] - 8192) < 1e-6


def test_a_saved_camera_is_used_and_shared_without_private_details(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(lenses, "_cameras", lambda: {})
    project = Project(name="Secret Client")
    project.photos = [_photo(focal_mm=35.0, focal_35=35.0, serial="camera XYZ123",
                             lat=19.5, lon=-155.0)]
    project.results.model = {"origin": [0, 0, 0],
                             "lenses": [[8100, 8100, 4000, 2700, 0.01, -0.02, 0.001, 0.002, 0]]}
    project.results.cameras = [CameraResult("a.jpg")]
    project.results.reprojection_px = 0.5
    rows = [row for _, _, row in lenses.solved(project)]
    lenses.save(rows)
    lenses.save(rows)  # saving again replaces it
    assert lenses.saved_file().read_text().count("ZenmuseP1") == 1
    assert lenses.starting(project.photos[0])[2:5] == [4000, 2700, 0.01]
    [camera] = share.values(project)
    words = share.text(camera)
    assert "k1: 0.01" in words and "reprojection_px: 0.500" in words
    assert not any(x in words for x in ("Secret", "XYZ123", "19.5", "155", "a.jpg"))
    link = share.link(camera, "https://f/x?a={camera}&b=%7Bk1%7D")
    assert link == "https://f/x?a=DJI%20ZenmuseP1&b=0.01"
