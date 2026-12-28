import numpy as np

from photogrammetry.core import contours


def _slope(n=11):
    """A plane rising 1 in 10 to the east, as a TIN."""
    x, y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    points = np.column_stack([x.ravel(), y.ravel(), 10 + x.ravel() / 4])
    at = np.arange(n * n).reshape(n, n)
    a, b, c, d = (at[:-1, :-1].ravel(), at[:-1, 1:].ravel(),
                  at[1:, :-1].ravel(), at[1:, 1:].ravel())
    return points, np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])


def test_lines_run_where_the_surface_has_that_height():
    lines = contours.of_tin(*_slope(), 1.0)
    assert [h for h, _ in sorted(lines, key=lambda x: x[0])] == [11.0, 12.0]
    for height, xy in lines:
        assert np.allclose(xy[:, 0], (height - 10) * 4)
        assert xy[:, 1].min() == 0 and xy[:, 1].max() == 10


def test_short_lines_are_left_out_and_left_out_lines_are_remembered(tmp_path):
    points, faces = _slope(3)
    assert contours.of_tin(points, faces, 0.25, least=50) == []
    lines = contours.of_tin(*_slope(), 1.0)
    contours.save(tmp_path / "c.npz", lines, {1}, "made")
    back, out, made = contours.load(tmp_path / "c.npz")
    assert out == {1} and made == "made" and len(back) == len(lines)
    assert contours.left_out_again(back, out, lines[::-1], 1.0) == {0}
