"""Shared builders for the tests."""
from __future__ import annotations

import math

import cv2
import numpy as np

from rm_phase5_map.params import load_params
from rm_phase5_map.vision import load_calibration, scaled_calibration


def params_in(tmp_path, **changes):
    p = load_params()
    p.output.results_dir = str(tmp_path / "results")
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        setattr(getattr(p, section), key, value)
    return p


def calib_720(p):
    return scaled_calibration(load_calibration(p.calibration_path), 1280, 720)


def pixel_for_bearing(beta, calib):
    """The (distorted) pixel whose bearing is beta: the inverse of bearing_from_pixel."""
    pts = np.array([[[-math.tan(beta), 0.0, 1.0]]], dtype=np.float64)
    uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), calib.K, calib.dist)
    return float(uv[0, 0, 0]), float(uv[0, 0, 1])


def geometry_bearings(D, s, y2, y3, heading=0.0):
    """Bearings (left positive) of Tag 1, 2, 3 seen from (s, 0) with the robot turned by heading."""
    return tuple(math.atan2(y, D - s) - heading for y in (0.0, y2, y3))
