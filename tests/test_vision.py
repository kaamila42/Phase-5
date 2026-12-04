import math

import cv2
import numpy as np
import pytest

from rm_phase5_map.vision import (Detection, TagDetector, bearing_from_pixel, load_calibration,
                                  scaled_calibration, three_tags)

from helpers import calib_720, params_in, pixel_for_bearing


def test_phase4_calibration_scaled_to_720p(tmp_path):
    p = params_in(tmp_path)
    c360, c720 = load_calibration(p.calibration_path), calib_720(p)
    assert (c360.width, c360.height) == (640, 360)
    assert c720.fx == pytest.approx(2 * c360.fx) and c720.fx == pytest.approx(630.182, abs=0.001)
    with pytest.raises(ValueError):
        scaled_calibration(c360, 1280, 960)


def test_bearing_sign_and_inverse(tmp_path):
    c720 = calib_720(params_in(tmp_path))
    cx = c720.K[0, 2]
    assert bearing_from_pixel(cx - 200, 360, c720) > 0 > bearing_from_pixel(cx + 200, 360, c720)
    for beta in (-0.6, -0.25, 0.0, 0.3, 0.55):
        u, v = pixel_for_bearing(beta, c720)
        assert bearing_from_pixel(u, v, c720) == pytest.approx(beta, abs=1e-5)


def test_three_tags_left_to_right():
    d = lambda i, b: Detection(i, 0.0, 0.0, b, None)
    t1, t2, t3 = three_tags([d(7, 0.01), d(5, 0.29), d(9, -0.24)])
    assert (t1.tag_id, t2.tag_id, t3.tag_id) == (7, 5, 9)
    assert three_tags([d(7, 0.0), d(5, 0.3)]) is None


def _marker(ident, side):
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dic, ident, side)
    return cv2.aruco.drawMarker(dic, ident, side)


def test_detector_finds_the_three_tags(tmp_path):
    calib = calib_720(params_in(tmp_path))
    img = np.full((720, 1280), 255, np.uint8)
    for ident, u in ((5, 250), (7, 640), (9, 1000)):
        img[300:420, u - 60:u + 60] = _marker(ident, 120)
    t1, t2, t3 = three_tags(TagDetector("tag36h11").detect(img, calib))
    assert (t1.tag_id, t2.tag_id, t3.tag_id) == (7, 5, 9)
    assert t2.u == pytest.approx(250, abs=1.0) and t2.bearing > 0 > t3.bearing
    assert t2.bearing == pytest.approx(math.atan2(calib.K[0, 2] - 250, calib.fx), abs=0.03)
