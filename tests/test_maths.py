import math

import pytest

from rm_phase5_map import measure


def test_wrap_and_relative_bearing():
    assert measure.wrap(math.pi + 0.1) == pytest.approx(-math.pi + 0.1)
    assert measure.relative_bearing(-3.0, 0.5) == pytest.approx(-3.5 + 2 * math.pi)
    assert measure.relative_bearing(0.30, 0.02) == pytest.approx(0.28)


def test_sigma_beta_floor():
    alpha = 630.18
    quiet = [0.3 + 1e-4 * ((-1) ** k) for k in range(200)]
    out = measure.sigma_beta(quiet, quiet, alpha)
    assert out["floor_used"] and out["sigma_beta_rad"] == pytest.approx(math.sqrt(2) / alpha)
    noisy = [0.3 + 0.01 * ((-1) ** k) for k in range(200)]
    out = measure.sigma_beta(quiet, noisy, alpha)
    assert not out["floor_used"] and out["sigma_beta_rad"] == pytest.approx(out["std_z4_rad"])
    assert out["R_rad2"] == pytest.approx(out["sigma_beta_rad"] ** 2)


def test_rms_and_speed_profile():
    assert measure.rms([-0.02, 0.01, -0.03]) == pytest.approx(math.sqrt(0.0014 / 3))
    kw = dict(max_speed=0.10, accel=0.15, decel=0.10, min_speed=0.02, tolerance=0.003)
    assert measure.speed_command(0.002, 5.0, **kw) == 0.0
    assert measure.speed_command(0.5, 0.0, **kw) == pytest.approx(0.02)
    assert measure.speed_command(0.5, 5.0, **kw) == pytest.approx(0.10)
    assert measure.speed_command(0.01, 5.0, **kw) == pytest.approx(math.sqrt(2 * 0.10 * 0.01))
