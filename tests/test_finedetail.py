from photogrammetry.core import area, finedetail
from photogrammetry.core.project import Feature, Project


def _outline(x):
    return Feature(area.FINE, "polygon", [[x, 0, None], [x + 10, 0, None], [x + 10, 5, None]])


def test_edited_or_new_outline_is_not_in_cloud(tmp_path):
    project = Project(features=[_outline(0)])
    cloud = tmp_path / "dense.las"
    assert finedetail.measured(cloud) == set()
    finedetail.record(cloud, project)
    first = finedetail.key(project.features[0])
    assert finedetail.measured(cloud) == {first}
    project.features[0].vertices[0][2] = 12.0  # a height changes nothing on the ground
    assert finedetail.key(project.features[0]) == first
    project.features[0].vertices[0][0] = 1.0
    project.features.append(_outline(100))
    assert not {finedetail.key(f) for _, f in finedetail.outlines(project)} & finedetail.measured(cloud)
