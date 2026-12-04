"""Camera: the Phase 4 calibration, the three tags in a picture and their bearings.

Calibration (Phase 4): config/camera_calibration.yaml, 640x360, fx = 315.091, cx = 317.518.
The run uses the 720p stream, the same picture scaled by 2, so K is scaled by 2
(alpha = fx = 630.182 px); the distortion coefficients stay as they are.

Bearing (N2): the tag centre is undistorted to (x_n, y_n), then beta = atan2(-x_n, 1), left of
the picture centre positive.  Without distortion this is beta = arctan((u0 - u) / alpha).

The three tags: in every picture they are taken left to right as Tag 2 (left, +y), Tag 1
(middle, straight ahead) and Tag 3 (right).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml

FAMILIES = {"tag16h5": "DICT_APRILTAG_16h5", "tag25h9": "DICT_APRILTAG_25h9",
            "tag36h10": "DICT_APRILTAG_36h10", "tag36h11": "DICT_APRILTAG_36h11"}


@dataclass
class Calibration:
    K: np.ndarray            # 3x3 camera matrix
    dist: np.ndarray         # distortion coefficients (k1 k2 p1 p2 k3)
    width: int
    height: int

    @property
    def fx(self) -> float:
        """alpha: the focal length in pixels for this picture size."""
        return float(self.K[0, 0])


def load_calibration(path) -> Calibration:
    """Read a ROS camera-calibration YAML."""
    with open(Path(path).expanduser()) as stream:
        d = yaml.safe_load(stream)
    K = np.array(d["camera_matrix"]["data"], dtype=float).reshape(3, 3)
    dist = np.array(d["distortion_coefficients"]["data"], dtype=float)
    return Calibration(K, dist, int(d["image_width"]), int(d["image_height"]))


def scaled_calibration(calib: Calibration, width: int, height: int) -> Calibration:
    """The same calibration for a picture of another size with the same shape (640x360 -> 1280x720)."""
    if (width, height) == (calib.width, calib.height):
        return calib
    sx, sy = width / calib.width, height / calib.height
    if abs(sx - sy) > 0.01 * sx:
        raise ValueError(f"picture {width}x{height} does not have the calibration's shape "
                         f"({calib.width}x{calib.height})")
    K = calib.K.copy()
    K[0, :] *= sx
    K[1, :] *= sy
    return Calibration(K, calib.dist.copy(), int(width), int(height))


def quad_center(corners: np.ndarray) -> np.ndarray:
    """Tag centre in the picture: where the two diagonals of the tag cross (Phase 4)."""
    c0, c1, c2, c3 = corners.astype(float)
    d1, d2 = c2 - c0, c3 - c1
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
    if abs(np.linalg.det(A)) < 1e-9:
        return corners.mean(axis=0)
    t, _ = np.linalg.solve(A, c1 - c0)
    return c0 + t * d1


def bearing_from_pixel(u: float, v: float, calib: Calibration) -> float:
    """Bearing of a picture point, left positive, after undistortion (N2)."""
    pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
    xn, _ = cv2.undistortPoints(pts, calib.K, calib.dist)[0, 0]
    return math.atan2(-xn, 1.0)


@dataclass
class Detection:
    tag_id: int
    u: float                 # centre column, px
    v: float                 # centre row, px
    bearing: float           # rad, left positive
    corners: np.ndarray      # 4x2


class TagDetector:
    """OpenCV AprilTag detector, Phase 4 settings (sub-pixel AprilTag corner refinement)."""

    def __init__(self, family: str = "tag36h11"):
        if family not in FAMILIES:
            raise ValueError(f"unsupported AprilTag family {family!r}")
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, FAMILIES[family]))
        params = (cv2.aruco.DetectorParameters_create()
                  if hasattr(cv2.aruco, "DetectorParameters_create")
                  else cv2.aruco.DetectorParameters())
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self._dictionary, self._params = dictionary, params
        self._detector = (cv2.aruco.ArucoDetector(dictionary, params)
                          if hasattr(cv2.aruco, "ArucoDetector") else None)

    def detect(self, frame: np.ndarray, calib: Calibration) -> List[Detection]:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._detector is not None:
            polygons, ids = self._detector.detectMarkers(gray)[:2]
        else:
            polygons, ids = cv2.aruco.detectMarkers(gray, self._dictionary, parameters=self._params)[:2]
        out = []
        for poly, ident in zip(polygons, ids.flatten() if ids is not None else []):
            corners = poly.reshape(4, 2)
            u, v = quad_center(corners)
            out.append(Detection(int(ident), float(u), float(v), bearing_from_pixel(u, v, calib), corners))
        return out


def three_tags(dets: List[Detection]) -> Optional[Tuple[Detection, Detection, Detection]]:
    """(Tag 1, Tag 2, Tag 3) when the picture shows exactly three tags, else None.

    Left to right: the largest bearing is Tag 2, the middle one Tag 1, the smallest Tag 3.
    """
    if len(dets) != 3:
        return None
    left, middle, right = sorted(dets, key=lambda d: d.bearing, reverse=True)
    return middle, left, right
