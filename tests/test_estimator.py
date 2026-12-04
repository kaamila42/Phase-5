"""K11-K24 as one function, run on the brief's worked example: it must reproduce every number."""
import math

import numpy as np
import pytest

from rm_phase5_map.estimator import initialise, kalman_step, pairwise, run_filter, stage5

READINGS = [(+0.244979, 2, "start"), (-0.185348, 3, "start"),
            (+0.484478, 2, "halfway"), (-0.375961, 3, "halfway")]


def _init():
    # truth D 2.400, y2 +0.600, y3 -0.450; sensor 5 % high: D_r 2.520, s_o 1.260
    return initialise(2.520, 1.260, 0.484478, -0.375961, sigma_r=0.126, sigma_s=0.0252, sigma_rel=0.0020)


def test_initialise_K6_K10():
    i = _init()
    assert i["R"] == pytest.approx(0.00000400)
    assert i["x"] == pytest.approx([2.520, 1.260, 0.663158, -0.497368], abs=1e-6)
    assert np.diag(i["P"]) == pytest.approx([0.015876, 0.000635, 0.090, 0.090], abs=1e-6)


def test_one_update_in_full_K11_K24():
    i = _init()
    x, P, r = kalman_step(i["x"], i["P"], 0.244979, 2, "start", i["R"])
    assert r["a"] == pytest.approx(2.520)                                   # K13
    assert r["q"] == pytest.approx(6.790178, abs=1e-6)                      # K14
    assert r["h"] == pytest.approx(0.257324, abs=1e-6)                      # K15
    assert r["e"] == pytest.approx(-0.012345, abs=1e-6)                     # K16
    assert r["H"] == pytest.approx([-0.097664, 0.0, 0.371124, 0.0], abs=1e-6)          # K17
    assert r["g"] == pytest.approx([-0.00155052, 0.0, 0.03340118, 0.0], abs=1e-8)     # K18
    assert r["S"] - 0.000004 == pytest.approx(0.01254742, abs=1e-8)         # K19
    assert r["S"] == pytest.approx(0.01255142, abs=1e-8)
    assert round(r["d2"], 2) == 0.01 and r["accepted"]                       # K20
    assert r["K"] == pytest.approx([-0.1235, 0.0, 2.6611, 0.0], abs=1e-4)   # K21
    assert x == pytest.approx([2.5215, 1.2600, 0.6303, -0.4974], abs=1e-4)  # K22
    assert math.sqrt(P[0, 0]) == pytest.approx(0.1252, abs=1e-4)            # K24
    assert math.sqrt(P[2, 2]) == pytest.approx(0.0334, abs=1e-4)
    assert not r["P_grew"] and r["P_symmetric"]
    assert 0.244979 - math.atan2(x[2], x[0]) == pytest.approx(0.000028, abs=1e-6)     # substitute back


@pytest.mark.parametrize("passes, D, s, sD, d12, s12, d13, s13, d23, s23", [
    (1, 2.410, 1.270, 0.051, 0.602, 0.015, 0.450, 0.012, 1.053, 0.026),
    (10, 2.424, 1.273, 0.044, 0.606, 0.011, 0.454, 0.008, 1.060, 0.020),
    (100, 2.424, 1.273, 0.044, 0.606, 0.011, 0.455, 0.008, 1.061, 0.019)])
def test_all_four_readings_again_and_again(passes, D, s, sD, d12, s12, d13, s13, d23, s23):
    i = _init()
    x, P, records = run_filter(i["x"], i["P"], i["R"], READINGS * passes)
    d = pairwise(x, P)
    got = [x[0], x[1], math.sqrt(P[0, 0]), d["d12"], d["sigma12"], d["d13"], d["sigma13"], d["d23"], d["sigma23"]]
    assert [round(v, 3) for v in got] == [D, s, sD, d12, s12, d13, s13, d23, s23]
    assert all(r["accepted"] for r in records)
    out = stage5(x, P, 2.520, 1.260, records)
    assert out["K28"]["rejected"] == 0 and not out["K24_checks"]["P_grew"]
