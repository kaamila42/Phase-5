import json
import math

import numpy as np
import pytest

from rm_phase5_map import measure
from rm_phase5_map.results import print_summary, sigma_s, store_travel, summarise
from rm_phase5_map.trial_log import write_json

from helpers import geometry_bearings, params_in

D, S, Y2, Y3 = 2.0, 1.0, 0.6, -0.5


def _rows(s, n, heading, jitter, rng):
    rows = []
    for k in range(n):
        h = heading + rng.normal(0, 0.003)               # the heading wobbles between pictures
        b1, b2, b3 = (x + rng.normal(0, jitter) for x in geometry_bearings(D, s, Y2, Y3, h))
        rows.append((k, 0.05 * k, b1, b2, b3, measure.relative_bearing(b2, b1),
                     measure.relative_bearing(b3, b1)))
    return rows


def test_steps_3_4_and_stage1(tmp_path, capsys):
    rng = np.random.default_rng(1)
    p = params_in(tmp_path)
    start, half = _rows(0.0, 200, 0.02, 0.0005, rng), _rows(S, 200, -0.03, 0.004, rng)
    s = summarise(start, half, [2.2] * 50, 1.002, 630.182, p)
    z = s["step3"]
    assert z["z1"]["mean_rad"] == pytest.approx(math.atan2(Y2, D), abs=3e-4)
    assert z["z2"]["mean_rad"] == pytest.approx(math.atan2(Y3, D), abs=3e-4)
    assert z["z3"]["mean_rad"] == pytest.approx(math.atan2(Y2, D - S), abs=1e-3)
    assert z["z4"]["mean_rad"] == pytest.approx(math.atan2(Y3, D - S), abs=1e-3)
    # heading wobble is in every beta but cancels in z (same picture)
    assert s["step1_start"]["beta2"]["std_rad"] > 0.002 and z["z1"]["std_rad"] < 0.0012
    sb = s["step4"]["sigma_beta"]
    assert not sb["floor_used"] and sb["sigma_beta_rad"] == pytest.approx(math.sqrt(2) * 0.004, rel=0.15)
    assert s["step4"]["sigma_r_m"] == pytest.approx(0.11)
    assert s["stage1"]["K2"]["D_r_m"] == pytest.approx(2.315)             # r + 0.115 m
    assert s["stage1"]["K3"]["s_o_m"] == 1.002
    print_summary("t1", s)
    assert "z3 = beta4 - beta1" in capsys.readouterr().out


def test_sigma_s_from_taped_runs(tmp_path):
    p = params_in(tmp_path)
    for label, s_o, tape in (("calibration/t1", 1.0, 0.98), ("calibration/t2", 1.0, 1.01),
                             ("calibration/t3", 1.0, 0.97), ("calibration/t4", 1.0, None),
                             ("t1", 1.0, 0.50)):           # a taped trial must not count
        d = p.results_dir / label
        d.mkdir(parents=True)
        write_json(d / "summary.json", {"step2_at_s": {"s_o_m": s_o}})
        if tape is not None:
            store_travel(d, tape)
    out = sigma_s(p.results_dir)
    assert out["n"] == 3 and out["sigma_s_m"] == pytest.approx(math.sqrt(0.0014 / 3))
    assert json.loads((p.results_dir / "calibration" / "t1" / "summary.json").read_text())["tape_travel_m"] == 0.98


def test_stage2_reproduces_the_worked_example():
    from rm_phase5_map.estimator import initialise
    init = initialise(2.520, 1.260, 0.484478, -0.375961, sigma_r=0.126, sigma_s=0.0252, sigma_rel=0.0020)
    D, s, y2, y3 = init["x"]
    assert (D, s) == (2.520, 1.260)
    assert y2 == pytest.approx(0.663158, abs=1e-6) and y3 == pytest.approx(-0.497368, abs=1e-6)
    assert np.diag(init["P"]) == pytest.approx([0.015876, 0.000635, 0.090, 0.090], abs=1e-6)
    assert init["R"] == pytest.approx(0.00000400)


def test_score_errors_are_estimate_minus_tape(tmp_path):
    from rm_phase5_map.results import score
    root = tmp_path / "results"
    for t, d12, d13, d23 in (("t1", 0.77, 0.88, 1.65), ("t2", 0.75, 0.85, 1.60)):
        (root / t).mkdir(parents=True)
        write_json(root / t / "summary.json", {"status": "OK", "stage1": {"K2": {"r_m": 2.1}},
                                               "step2_at_s": {"s_o_m": 1.1}})
        write_json(root / t / "estimate.json", {"x": {"D": 2.2, "s": 1.0, "y2": d12, "y3": -d13},
                    "K25_K26": {"d12": d12, "sigma12": 0.02, "d13": d13, "sigma13": 0.02,
                                "d23": d23, "sigma23": 0.04}})
    (root / "calibration" / "t1").mkdir(parents=True)            # calibration runs are not scored
    write_json(root / "calibration" / "t1" / "summary.json", {"status": "OK"})
    o = score(root, {"d12": 0.74, "d13": 0.86, "d23": 1.60})
    assert [r["trial"] for r in o["trials"]] == ["t1", "t2"]
    p12 = o["pairs"]["d12"]
    assert p12["mean_error_m"] == pytest.approx((0.03 + 0.01) / 2)
    assert p12["mean_abs_error_m"] == pytest.approx(0.02) and p12["same_sign"]
    assert o["pairs"]["d13"]["min_error_m"] == pytest.approx(-0.01) and not o["pairs"]["d13"]["same_sign"]
    assert (root / "score.json").exists() and (root / "score.csv").exists()
