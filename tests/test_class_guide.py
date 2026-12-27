from photogrammetry.core.asprs import Tested
from photogrammetry.ui.class_guide import tightest, verdict


def test_verdict_and_tightest():
    run = Tested(count=5, fit=0.46, survey=0.91, target=None)  # tested RMSE 1.02 cm
    assert verdict(run, 8.5) == "\u2713"
    assert verdict(run, 1.5) == "Survey too coarse"
    assert verdict(Tested(5, 9.0, 0.91, None), 8.5) == "Not met"
    assert verdict(None, 8.5) == ""
    assert tightest(run) == 2.0
    assert tightest(Tested(5, 0, 1.25, None)) == 2.5
