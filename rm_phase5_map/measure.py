"""The small formulas of Phase 5 (brief N1-N7)."""
from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np


def wrap(angle: float) -> float:
    """wrap(psi) = atan2(sin psi, cos psi), into (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def relative_bearing(beta_i: float, beta_1: float) -> float:
    """z = beta_i - beta_1 from the same picture, wrapped (N1)."""
    return wrap(beta_i - beta_1)


def mean_std(values: Iterable[float]) -> Tuple[float, float, int]:
    """Mean, standard deviation (n - 1) and count."""
    a = np.asarray(list(values), dtype=float)
    if a.size == 0:
        return float("nan"), float("nan"), 0
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0, int(a.size)


def bearing_noise_floor(alpha_px: float) -> float:
    """sqrt(2)/alpha: one pixel's flicker in each of two markers (N5)."""
    return math.sqrt(2.0) / float(alpha_px)


def sigma_beta(z_tag2: Iterable[float], z_tag3: Iterable[float], alpha_px: float) -> dict:
    """N3-N5: std of z at s for Tag 2 and Tag 3, the larger, never below sqrt(2)/alpha."""
    s2, s3 = mean_std(z_tag2)[1], mean_std(z_tag3)[1]
    floor = bearing_noise_floor(alpha_px)
    used = max(s2, s3, floor)
    return {"std_z3_rad": s2, "std_z4_rad": s3, "floor_rad": floor, "sigma_beta_rad": used,
            "floor_used": max(s2, s3) < floor, "R_rad2": used * used}


def speed_command(remaining: float, elapsed: float, max_speed: float, accel: float,
                  decel: float, min_speed: float, tolerance: float) -> float:
    """Forward speed for a drive that ends after `remaining` metres of odometry travel.

    Ramps up at `accel`, never above `max_speed`, slows to sqrt(2 decel remaining) near the end;
    zero once the odometry is within `tolerance` of s (the stop is from odometry alone).
    """
    if remaining <= tolerance:
        return 0.0
    v = min(max_speed, accel * max(elapsed, 0.0), math.sqrt(2.0 * decel * remaining))
    return max(v, min_speed)


def rms(values: Iterable[float]) -> float:
    a = np.asarray(list(values), dtype=float)
    return float(math.sqrt(np.mean(a * a))) if a.size else float("nan")
