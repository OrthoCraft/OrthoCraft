import numpy as np

from photogrammetry.core import dem


def test_a_hole_below_a_wall_is_filled_from_the_low_side():
    z = np.full((200, 200), 100.0, np.float32)
    z[:, 100:] = 104.0  # the top of a wall running north
    have = np.ones(z.shape, bool)
    have[60:140, 70:104] = False  # unseen beside it
    z[60:140, 70:104] = 103.0  # as filled from all round: a mound
    east = [("BREAKLINE", np.array([[100.0, -5.0, 104.0], [100.0, -195.0, 104.0]])),
            ("BREAKLINE", np.array([[99.7, -5.0, 100.0], [99.7, -195.0, 100.0]]))]
    dem.fill_to_lines(z, have, 0.0, 0.0, 1.0, east, "us-ft")
    assert abs(z[100, 95] - 100.0) < 0.2
    assert abs(z[100, 106] - 104.0) < 0.2


def test_crossing_breaklines_are_found_but_not_wall_corners():
    from photogrammetry.core import breaklines
    from photogrammetry.core.project import KIND_LINE, Feature, Layer, Project
    project = Project()
    project.layers = [Layer("BREAKLINE", "#ffffff", breakline=True)]

    def line(*points):
        return Feature("BREAKLINE", KIND_LINE, [list(p) for p in points])

    project.features = [line((0, 0, 10), (100, 100, 10)), line((0, 100, 12), (100, 0, 12))]
    assert breaklines.crossings(project) == [(50.0, 50.0, 12.0)]
    # the top and bottom of a wall, each overshooting the other at a corner
    project.features = [line((0, 0, 10), (100, 0, 10), (100, 100, 10)),
                        line((0, 0.2, 7), (100.2, 0.2, 7), (99.8, 100, 7))]
    assert not [at for at in breaklines.crossings(project) if at[1] < 1]
