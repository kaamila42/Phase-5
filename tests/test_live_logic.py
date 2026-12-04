"""The run's order of steps and its odometry stop, with ROS replaced by stand-ins.

Wheel messages echo the last speed command; nothing about the robot's motion is modelled.
"""
import importlib
import sys
import types

import numpy as np
import pytest

from rm_phase5_map.odometry import WHEEL_NAMES
from rm_phase5_map.trial_log import new_run_dir
from rm_phase5_map.vision import Detection

from helpers import calib_720, geometry_bearings, params_in

CLOCK = [0.0]
FRAME = np.zeros((720, 1280, 3), np.uint8)


class _Pub:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg.linear.x)


class _Client:
    def __init__(self):
        self.calls = []

    def service_is_ready(self):
        return True

    def call_async(self, request):
        self.calls.append(request.data)
        return types.SimpleNamespace(done=lambda: True, result=lambda: types.SimpleNamespace(success=True))


class _Node:
    def __init__(self, name):
        self.pubs, self.client = [], _Client()

    def create_client(self, *a):
        return self.client

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(CLOCK[0] * 1e9)))

    def create_publisher(self, *a):
        self.pubs.append(_Pub())
        return self.pubs[-1]

    def create_subscription(self, *a):
        pass

    def create_timer(self, *a):
        pass


@pytest.fixture
def live(monkeypatch):
    ns = types.SimpleNamespace
    vec = lambda: ns(x=0.0, y=0.0, z=0.0)
    for name, mod in {
        "rclpy": ns(init=lambda **k: None, ok=lambda: False, shutdown=lambda: None),
        "rclpy.node": ns(Node=_Node), "rclpy.executors": ns(SingleThreadedExecutor=object),
        "rclpy.qos": ns(QoSProfile=lambda **k: None, ReliabilityPolicy=ns(BEST_EFFORT=1),
                        qos_profile_sensor_data=None),
        "cv_bridge": ns(CvBridge=lambda: ns(imgmsg_to_cv2=lambda msg, encoding: msg.frame)),
        "geometry_msgs.msg": ns(Twist=lambda: ns(linear=vec(), angular=vec())),
        "sensor_msgs.msg": ns(Image=object, JointState=object, Range=object),
        "std_srvs.srv": ns(SetBool=ns(Request=lambda data=False: ns(data=data))),
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules.pop("rm_phase5_map.live", None)
    yield importlib.import_module("rm_phase5_map.live")
    sys.modules.pop("rm_phase5_map.live", None)


def _node(live, tmp_path, n=5, taped=False):
    CLOCK[0] = 0.0
    p = params_in(tmp_path, run__frames_per_burst=n)
    if taped:                                              # an earlier run with its taped travel
        from rm_phase5_map.trial_log import write_json
        cal = p.results_dir / "calibration" / "t1"
        cal.mkdir(parents=True)
        write_json(cal / "summary.json", {"status": "OK", "step2_at_s": {"s_o_m": 1.0}, "tape_travel_m": 0.95})
    node = live.Run(p, "t1", new_run_dir(p.results_dir, "t1"))
    node.calib = calib_720(p)
    return node


def _dets(s):
    out = []
    for ident, u, b in zip((7, 5, 9), (640.0, 300.0, 1000.0), geometry_bearings(2.0, s, 0.6, -0.5)):
        corners = np.array([[u - 20, 340], [u + 20, 340], [u + 20, 380], [u - 20, 380]], float)
        out.append(Detection(ident, u, 360.0, b, corners))
    return out


def _step(node, v=0.0, odometry=True, dets=None):
    CLOCK[0] += 0.05
    if odometry:
        node.on_wheels(types.SimpleNamespace(name=list(WHEEL_NAMES), velocity=[v / 0.05] * 4))
    node.on_tof(types.SimpleNamespace(range=2.2))
    if dets is not None:
        node.on_detections(CLOCK[0], FRAME, dets)
    node.tick()


def _last_cmd(node):
    return node.pubs[0].sent[-1] if node.pubs[0].sent else 0.0


def test_run_order_and_odometry_stop(live, tmp_path):
    node, states, sent_at_release = _node(live, tmp_path), [], None
    for _ in range(600):
        v = _last_cmd(node) if node.state in ("DRIVE", "SETTLE") else 0.0
        burst = node.state in ("WAIT_SENSORS", "START_BURST", "HALF_BURST")
        _step(node, v=v, dets=_dets(node.s_path) if burst else None)
        if not states or states[-1] != node.state:
            states.append(node.state)
            if node.state == "RELEASE":
                sent_at_release = len(node.pubs[0].sent)
        if node.finished:
            break
    assert states == ["ENGAGE", "START_BURST", "DRIVE", "SETTLE", "RELEASE", "HALF_BURST", "DONE"]
    assert node.client.calls == [True, False]               # motors on at the start, off at s
    assert len(node.pubs[0].sent) == sent_at_release        # no speed command after s
    data = node.data()
    assert node.D_r == pytest.approx(2.2 + 0.115) and node.s_target == pytest.approx((2.2 + 0.115) / 2)
    assert data["status"] == "OK" and data["s_o"] == pytest.approx(node.s_target, abs=0.004)   # s = D_r/2
    assert len(data["start_rows"]) == 5 and len(data["half_rows"]) == 5 and data["tof_readings"]
    assert max(node.pubs[0].sent) <= 0.10 + 1e-9 and node.pubs[0].sent[-1] == 0.0
    node.request_stop("Ctrl-C")                             # after the run: stays OK
    assert node.status == "OK" and node.reason is None
    assert data["half_rows"][0][5] == pytest.approx(geometry_bearings(2.0, data["s_o"], 0.6, -0.5)[1],
                                                    abs=1e-9)


def test_stops_when_odometry_stops(live, tmp_path):
    node = _node(live, tmp_path)
    for _ in range(600):
        driving = node.state == "DRIVE" and node.s_path > 0.3
        v = _last_cmd(node) if node.state in ("DRIVE", "SETTLE") else 0.0
        burst = node.state in ("WAIT_SENSORS", "START_BURST")
        _step(node, v=v, odometry=not driving, dets=_dets(0.0) if burst else None)
        if node.finished:
            break
    assert node.status == "STOPPED" and node.reason == "odometry stopped arriving"
    assert node.pubs[0].sent[-1] == 0.0 and not node.half_rows


def _marker(ident, side):
    import cv2
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dic, ident, side)
    return cv2.aruco.drawMarker(dic, ident, side)


def test_camera_pictures_reach_the_run_and_are_saved(live, tmp_path):
    import time
    node = _node(live, tmp_path, n=3)
    node.calib = None                                      # set from the first picture received
    img = np.full((720, 1280, 3), 255, np.uint8)
    for ident, u in ((5, 250), (7, 640), (9, 1000)):
        img[300:420, u - 60:u + 60] = _marker(ident, 120)[:, :, None]
    node.start_detection_thread()
    try:
        deadline = time.time() + 20
        while len(node.start_rows) < 3 and time.time() < deadline:
            _step(node)                                    # odometry and ToF, then the 20 Hz tick
            node.on_image(types.SimpleNamespace(frame=img.copy()))
            time.sleep(0.05)
    finally:
        node.stop_detection_thread()
    assert node.calib.fx == pytest.approx(630.182, abs=0.001)   # Phase 4 calibration at 720p
    assert len(node.start_rows) == 3 and node.start_rows[0][3] > 0 > node.start_rows[0][4]
    for k in range(3):
        assert (node.run_dir / "start" / f"{k:03d}.jpg").stat().st_size > 1000
    assert node.view_image() is not None


def test_unfinished_run_is_replaced_finished_run_is_kept(tmp_path):
    from rm_phase5_map.trial_log import write_json
    root = tmp_path / "results"
    d = new_run_dir(root, "t1")
    write_json(d / "summary.json", {"status": "STOPPED"})
    (d / "start" / "000.jpg").write_bytes(b"x")
    d = new_run_dir(root, "t1")                             # replaced, old picture gone
    assert not (d / "start" / "000.jpg").exists() and (d / "halfway").is_dir()
    write_json(d / "summary.json", {"status": "OK"})
    with pytest.raises(FileExistsError):
        new_run_dir(root, "t1")
    (root / "calibration" / "t1").mkdir(parents=True)           # never replaced by a run label
    with pytest.raises(ValueError):
        new_run_dir(root, "calibration")
    (root / "notes").mkdir()
    with pytest.raises(FileExistsError):
        new_run_dir(root, "notes")
    assert (root / "calibration" / "t1").is_dir() and (root / "notes").is_dir()


def test_live_map_and_filter_match_the_offline_stages(live, tmp_path):
    from rm_phase5_map import measure
    from rm_phase5_map.estimator import initialise, run_filter
    node = _node(live, tmp_path, n=5, taped=True)
    assert node.sigma_s_m == pytest.approx(0.05)
    seen_before_s = False
    for _ in range(600):
        v = _last_cmd(node) if node.state in ("DRIVE", "SETTLE") else 0.0
        burst = node.state in ("WAIT_SENSORS", "START_BURST", "HALF_BURST")
        _step(node, v=v, dets=_dets(node.s_path) if burst else None)
        if node.state == "DRIVE" and not seen_before_s:
            seen_before_s = node.map_image() is not None     # Tag 1 at D_r and the moving robot
        if node.finished:
            break
    assert seen_before_s and node.est is not None
    assert node.est["accepted"] + node.est["rejected"] == 4 * 5
    st, hf = node.start_rows, node.half_rows
    init = initialise(node.D_r, node.s_o, hf[0][5], hf[0][6], node.sigma_r, 0.05,
                      measure.bearing_noise_floor(node.calib.fx))
    readings = [r for k in range(5) for r in ((st[k][5], 2, "start"), (st[k][6], 3, "start"),
                                              (hf[k][5], 2, "halfway"), (hf[k][6], 3, "halfway"))]
    x, P, _ = run_filter(init["x"], init["P"], init["R"], readings)
    assert node.est["x"] == pytest.approx(x) and node.est["P"] == pytest.approx(P)
    img = node.map_image()
    assert img is not None and img.ndim == 3


def test_no_live_estimate_without_taped_travel(live, tmp_path):
    node = _node(live, tmp_path, n=3)
    for _ in range(600):
        v = _last_cmd(node) if node.state in ("DRIVE", "SETTLE") else 0.0
        burst = node.state in ("WAIT_SENSORS", "START_BURST", "HALF_BURST")
        _step(node, v=v, dets=_dets(node.s_path) if burst else None)
        if node.finished:
            break
    assert node.status == "OK" and node.est is None and node.map_image() is not None


def test_no_drive_when_the_range_is_outside_the_brief(live, tmp_path):
    node = _node(live, tmp_path, n=3)
    for _ in range(300):
        CLOCK[0] += 0.05
        node.on_wheels(types.SimpleNamespace(name=list(WHEEL_NAMES), velocity=[0.0] * 4))
        node.on_tof(types.SimpleNamespace(range=0.6))          # the floor, not the board
        if node.state in ("WAIT_SENSORS", "START_BURST"):
            node.on_detections(CLOCK[0], FRAME, _dets(0.0))
        node.tick()
        if node.finished:
            break
    assert node.status == "STOPPED" and "outside 1.6-2.6 m" in node.reason
    assert max(node.pubs[0].sent, default=0.0) == 0.0         # never moved
