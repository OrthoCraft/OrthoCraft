import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).parents[1] / "benchmarks" / "benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
bench.COVERED = bench.COVERED_AT["fairmont"]


def _run(z=0.10, cloud=0.05):
    return {"gsd": 0.04, "roles": {"1": "check", "106": "check"},
            "errors": {"1": {"e": 0.01, "n": 0.01, "z": z, "cloud": cloud},
                       "106": {"e": 0.0, "n": 0.0, "z": 0.0, "cloud": 3.5}}}


def test_identical_runs_still_allow_a_small_change():
    allowed = bench.limits([_run()] * 3, 0.05)
    assert allowed["1"]["z"] == (0.10, 0.025)
    assert not any(bench.changes(_run(0.12), allowed).values())
    assert bench.changes(_run(0.13), allowed)["coordinates"]
    assert not bench.changes(_run(0.13), allowed)["dense heights"]
    assert bench.changes(_run(cloud=None), allowed)["dense heights"] == ["1 cloud: missing"]


def test_a_wide_spread_never_loosens_the_survey_requirement():
    wild = [_run(-0.5), _run(0.0), _run(0.5)]
    allowed = bench.limits(wild, 0.05)
    assert not any(bench.changes(_run(0.4), allowed).values())  # the same as the baseline
    rmse, need, met = bench.accuracy(_run(0.4))["vertical"]
    assert need == 0.12 and not met  # and still not accurate enough


def test_the_covered_point_is_not_judged_on_the_cloud():
    assert bench.accuracy(_run())["dense heights"][0] == 0.05
    moved = _run()
    moved["errors"]["106"]["cloud"] = 0.0
    assert not bench.changes(moved, bench.limits([_run()] * 3, 0.05))["dense heights"]
