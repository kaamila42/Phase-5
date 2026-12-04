"""One run on the robot: step 1 at the start, drive to s by odometry, step 2 at s.

WAIT_SENSORS  odometry, ToF and camera streaming
ENGAGE        wheel motors on (driver service engage_wheels: true)
START_BURST   step 1: 200 pictures with all three tags -> beta1, beta2, beta3; ToF readings -> r
DRIVE         step 2: straight towards Tag 1 until the odometry reads s = D_r/2 (half the
              measured range, D_r = r + dx); no drive when D_r is outside 1.6-2.6 m (brief)
SETTLE        zero speed until the wheels are at rest; s_o = odometry travel
RELEASE       at s: no more speed commands, wheel motors off (engage_wheels: false)
HALF_BURST    step 2: 200 pictures at s -> beta1, beta4 (Tag 2), beta5 (Tag 3), motors off
DONE

Live map (second window): Tag 1 at D_r once step 1 is done, the robot moving by odometry, and
from the first picture at s the filter itself (Stages 2-4, one pass per picture: start Tag 2,
start Tag 3, s Tag 2, s Tag 3 of picture k), Tags 2 and 3 with their dotted 95 % ellipses.
sigma_s and sigma_rel come from the calibration runs (results/calibration/); sigma_r = 5 % of r.  The
files and the final numbers are written by Stages 2-5 after the run (phase5.py).

Every picture that gives a reading is saved as it is received: start/NNN.jpg and halfway/NNN.jpg,
NNN being the picture column of start.csv / halfway.csv.

The robot is stopped if the odometry stops arriving during the drive, on q/Esc in the window
and on Ctrl-C.  Threads as Phase 4: control and camera on their own executors, tag detection on a
worker thread (newest picture only), the window on the main thread.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState, Range
from std_srvs.srv import SetBool

from . import measure
from .estimator import ELLIPSE_K, initialise, kalman_step, map_image, map_view
from .odometry import is_stationary, wheel_velocity
from .params import Params
from .results import sigma_rel_calibration, sigma_s
from .view import LiveView, annotate
from .vision import TagDetector, load_calibration, scaled_calibration, three_tags

TOF_MIN_M, TOF_MAX_M = 0.1, 10.0          # DJI's range for the distance sensor
SENSOR_WAIT_S = 20.0
D_RANGE_M = (1.6, 2.6)                    # the brief: keep D between 1.6 and 2.6 m
SERVICE_WAIT_S = 5.0                      # answer time allowed for engage_wheels


class Run(Node):
    def __init__(self, params: Params, label: str, run_dir: Path):
        super().__init__("phase5_run")
        self.p, self.label, self.run_dir = params, label, Path(run_dir)
        self._next_wait_note, self._conversion_error = 5.0, False
        self.N = int(params.run.frames_per_burst)
        self.state, self.state_t = "WAIT_SENSORS", self.now()
        self.status, self.reason, self.finished = "OK", None, False
        self.lines = []                                     # terminal messages

        self.bridge = CvBridge()
        self.calib0 = load_calibration(params.calibration_path)
        self.calib = None                                   # scaled to the picture received
        self.detector = TagDetector(params.camera.tag_family)
        self.start_rows, self.half_rows = [], []
        self.last_dets, self.last_frame, self.frames_seen = [], None, 0

        self.last_odom_t, self.odom_hist = -1e9, deque()
        self.s_path, self.s_o = 0.0, None
        self.last_tof_t, self.last_tof, self.tof_start = -1e9, None, []

        # live map / filter
        taped = sigma_s(params.results_dir)               # calibration runs (results/calibration)
        self.sigma_s_m = taped["sigma_s_m"] if taped else None
        self.sigma_rel_cal = sigma_rel_calibration(params.results_dir)
        self.D_r = self.sigma_r = self.s_target = None
        self.est = None                                   # {"x", "P", "R", "accepted", "rejected"}
        self.map_version, self.map_limits = 0, None

        self._halted = False
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._frame, self._frame_t, self._frame_seq = None, 0.0, 0
        self._worker: Optional[threading.Thread] = None
        self._worker_stop = threading.Event()

        t = params.topics
        self.cmd_pub = self.create_publisher(Twist, t.cmd_topic, 10)
        self.engage_client = self.create_client(SetBool, t.engage_service)
        self._engage_future = None
        self.create_subscription(JointState, t.wheel_topic, self.on_wheels, qos_profile_sensor_data)
        self.create_subscription(Range, t.tof_topic, self.on_tof, qos_profile_sensor_data)
        self.create_timer(1.0 / params.motion.control_rate_hz, self.tick)
        self.camera_node = Node("phase5_camera")
        self.camera_node.create_subscription(
            Image, t.image_topic, self.on_image, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def set_state(self, state: str):
        self.state, self.state_t = state, self.now()
        self.lines.append(f"[{self.label}] {state}")

    def publish_cmd(self, v: float):
        msg = Twist()
        msg.linear.x = 0.0 if self._halted else float(v)
        self.cmd_pub.publish(msg)

    def halt(self):
        self._halted = True
        for _ in range(5):
            self.publish_cmd(0.0)
            time.sleep(0.02)

    def at_rest(self, now: float) -> bool:
        recent = [(v, w) for (t, v, w) in self.odom_hist if now - t <= 1.0]
        if len(recent) < 5:
            return False
        m = self.p.motion
        return is_stationary(float(np.mean([r[0] for r in recent])), float(np.mean([r[1] for r in recent])),
                             m.stationary_linear_mps, m.stationary_angular_radps)

    def stop(self, reason: str):
        """Zero speed; a drive in progress still settles so that s_o is recorded.  Once the run has
        finished (all pictures taken), a stop request only closes it: the run stays OK."""
        if self.finished:
            return
        self.publish_cmd(0.0)
        if self.status == "OK":
            self.status, self.reason = "STOPPED", reason
            self.lines.append(f"STOPPED: {reason}")
        if self.state == "DRIVE":
            self.set_state("SETTLE")
        elif self.state not in ("SETTLE", "DONE"):
            self.set_state("DONE")

    def wheel_motors(self, on: bool, waited: float) -> Optional[bool]:
        """Ask the driver to switch the wheel motors on/off.  None while waiting, then True when
        the driver answered, False when it did not answer within SERVICE_WAIT_S."""
        if self._engage_future is None:
            if self.engage_client.service_is_ready():
                self._engage_future = self.engage_client.call_async(SetBool.Request(data=on))
            elif waited > SERVICE_WAIT_S:
                return False
            return None
        if self._engage_future.done():
            result = self._engage_future.result()
            self._engage_future = None
            self.lines.append(f"wheel motors {'on' if on else 'off'}"
                              + ("" if result is not None and result.success else " (not confirmed)"))
            return True
        if waited > SERVICE_WAIT_S:
            self._engage_future = None
            return False
        return None

    def request_stop(self, reason: str):
        with self._lock:
            self.stop(reason)

    # ------------------------------------------------------------------ callbacks
    def on_wheels(self, msg: JointState):
        try:
            speeds = wheel_velocity(msg.name, msg.velocity)
        except ValueError:
            return
        if speeds is None:                                  # the arm's joint states
            return
        vx, _, wz = speeds
        with self._lock:
            t = self.now()
            dt, self.last_odom_t = t - self.last_odom_t, t
            self.odom_hist.append((t, vx, wz))
            while self.odom_hist and t - self.odom_hist[0][0] > 1.5:
                self.odom_hist.popleft()
            if self.state in ("DRIVE", "SETTLE") and 0.0 < dt < 1.0:
                self.s_path += vx * dt                      # odometry travel
                self.map_version += 1

    def on_tof(self, msg: Range):
        r = float(msg.range)
        with self._lock:
            self.last_tof_t, self.last_tof = self.now(), r
            if self.state == "START_BURST" and math.isfinite(r) and TOF_MIN_M <= r <= TOF_MAX_M:
                self.tof_start.append(r)

    def on_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as exc:
            if not self._conversion_error:
                self._conversion_error = True
                self.lines.append(f"camera picture could not be converted: {exc}")
            return
        with self._frame_cond:
            self._frame, self._frame_t = frame, self.now()
            self._frame_seq += 1
            self._frame_cond.notify_all()

    # ------------------------------------------------------------------ detection thread
    def start_detection_thread(self):
        self._worker = threading.Thread(target=self._detect_loop, name="phase5_detect", daemon=True)
        self._worker.start()

    def stop_detection_thread(self):
        self._worker_stop.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=2.0)

    def _detect_loop(self):
        seen = 0
        while not self._worker_stop.is_set():
            with self._frame_cond:
                while self._frame_seq == seen and not self._worker_stop.is_set():
                    self._frame_cond.wait(timeout=0.5)
                if self._worker_stop.is_set():
                    return
                frame, t, seen = self._frame, self._frame_t, self._frame_seq
            try:
                h, w = frame.shape[:2]
                if self.calib is None or (self.calib.width, self.calib.height) != (w, h):
                    self.calib = scaled_calibration(self.calib0, w, h)
                self.on_detections(t, frame, self.detector.detect(frame, self.calib))
            except Exception as exc:
                self.lines.append(f"detection error: {exc}")

    def on_detections(self, t: float, frame, dets):
        picture = None
        with self._lock:
            self.last_dets, self.last_frame = dets, frame
            self.frames_seen += 1
            place = {"START_BURST": "start", "HALF_BURST": "halfway"}.get(self.state)
            rows = {"start": self.start_rows, "halfway": self.half_rows}.get(place)
            tags = three_tags(dets)
            if rows is not None and tags and len(rows) < self.N:
                b1, b2, b3 = (d.bearing for d in tags)          # Tag 1, Tag 2, Tag 3
                picture = self.run_dir / place / f"{len(rows):03d}.jpg"
                rows.append((len(rows), t, b1, b2, b3,
                             measure.relative_bearing(b2, b1), measure.relative_bearing(b3, b1)))
                if place == "halfway":
                    self._live_pass(len(rows) - 1)
        if picture is not None and frame is not None:       # the snapshot of this reading
            cv2.imwrite(str(picture), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

    def _live_pass(self, k: int):
        """The filter on pass k: start picture k and the picture at s number k (called with the lock)."""
        if self.sigma_s_m is None or self.D_r is None or self.s_o is None or self.calib is None:
            return
        z3, z4 = self.half_rows[k][5], self.half_rows[k][6]
        if self.est is None:                                # Stage 2 on the first picture at s
            init = initialise(self.D_r, self.s_o, z3, z4, self.sigma_r, self.sigma_s_m,
                              self.sigma_rel_cal or measure.bearing_noise_floor(self.calib.fx))
            self.est = {"x": init["x"], "P": init["P"], "R": init["R"], "accepted": 0, "rejected": 0}
        if k >= len(self.start_rows):
            return
        e, st = self.est, self.start_rows[k]
        for z, tag, place in ((st[5], 2, "start"), (st[6], 3, "start"), (z3, 2, "halfway"), (z4, 3, "halfway")):
            e["x"], e["P"], rec = kalman_step(e["x"], e["P"], z, tag, place, e["R"])   # Stages 3, 4
            e["accepted" if rec["accepted"] else "rejected"] += 1
        self.map_version += 1

    def map_image(self):
        """The live map (rendered outside the lock: drawing takes tens of ms)."""
        with self._lock:
            if self.D_r is None:
                return None
            est = None if self.est is None else {k: (v.copy() if hasattr(v, "copy") else v)
                                                for k, v in self.est.items()}
            D_r, sigma_r, s_path, s_o = self.D_r, self.sigma_r, self.s_path, self.s_o
            k, n = len(self.half_rows), self.N
        if self.map_limits is None:
            self.map_limits = (-0.2, D_r + 0.6, 1.75)
        if est is None:
            view = {"title": f"{self.label} live: step 1 done, D_r = {D_r:.3f} m", "D": D_r,
                    "tag1_half": ELLIPSE_K * sigma_r, "robot_s": s_path,
                    "robot_label": "robot, odometry s" if s_o is None else "stop, odometry s_o",
                    "status": "" if self.sigma_s_m is not None else
                    "no calibration run with a taped travel (results/calibration): no live estimate"}
        else:
            view = map_view(est["x"], est["P"], f"{self.label} live: Stages 2-4",
                            f"pass {k}/{n}   readings accepted {est['accepted']}   rejected {est['rejected']}")
        return map_image(view, self.map_limits)

    # ------------------------------------------------------------------ 20 Hz control
    def tick(self):
        with self._lock:
            try:
                self._tick(self.now())
            except Exception as exc:                        # a bug must still stop the robot
                self.stop(f"internal error: {exc}")

    def _tick(self, now: float):
        m, elapsed = self.p.motion, now - self.state_t
        if self.state == "WAIT_SENSORS":
            missing = [name for name, ok in (("odometry", now - self.last_odom_t < m.odom_timeout_s),
                                             ("ToF", now - self.last_tof_t < 1.0),
                                             ("camera", self.frames_seen > 0)) if not ok]
            if not missing:
                self.set_state("ENGAGE")
            elif elapsed > SENSOR_WAIT_S:
                self.stop("not streaming: " + ", ".join(missing) + " (is the driver running?)")
            elif elapsed >= self._next_wait_note:
                self._next_wait_note += 5.0
                self.lines.append("waiting for: " + ", ".join(missing))
        elif self.state == "ENGAGE":
            answered = self.wheel_motors(True, elapsed)
            if answered:
                self.set_state("START_BURST")
            elif answered is False:
                self.stop(f"could not switch the wheel motors on ({self.p.topics.engage_service})")
        elif self.state == "START_BURST":
            if len(self.start_rows) >= self.N:
                if not self.tof_start:
                    return self.stop("no valid ToF reading during step 1")
                r = float(np.mean(self.tof_start))
                self.D_r, self.sigma_r = r + self.p.run.dx_m, 0.05 * r       # K2, N6
                if not D_RANGE_M[0] <= self.D_r <= D_RANGE_M[1]:
                    return self.stop(f"D_r = {self.D_r:.3f} m is outside {D_RANGE_M[0]}-{D_RANGE_M[1]} m:"
                                     " is the ToF reading the board?")
                self.s_target = self.D_r / 2.0                              # Required work 2
                self.lines.append(f"r = {r:.3f} m, D_r = r + {self.p.run.dx_m:.3f} = {self.D_r:.3f} m:"
                                  f" drive s = D_r/2 = {self.s_target:.3f} m by odometry")
                self.map_version += 1
                self.s_path = 0.0
                self.set_state("DRIVE")
        elif self.state == "DRIVE":
            if now - self.last_odom_t > m.odom_timeout_s:
                return self.stop("odometry stopped arriving")
            v = measure.speed_command(self.s_target - self.s_path, elapsed, m.max_speed_mps,
                                      m.accel_mps2, m.decel_mps2, m.min_speed_mps, m.stop_tolerance_m)
            self.publish_cmd(v)
            if v == 0.0:
                self.set_state("SETTLE")
        elif self.state == "SETTLE":
            self.publish_cmd(0.0)
            if self.at_rest(now) or elapsed > m.settle_timeout_s:
                self.s_o = self.s_path                      # K3
                self.lines.append(f"stopped at s_o = {self.s_o:.3f} m by odometry")
                self.set_state("RELEASE" if self.status == "OK" else "DONE")
        elif self.state == "RELEASE":                       # no commands from here on
            if elapsed >= 0.5:                              # past the driver's 0.45 s timeout
                answered = self.wheel_motors(False, elapsed - 0.5)
                if answered is False:
                    self.lines.append("wheel motors could not be switched off; no commands are sent")
                if answered is not None:
                    self.set_state("HALF_BURST")
        elif self.state == "HALF_BURST":
            if len(self.half_rows) >= self.N:
                self.set_state("DONE")
        if self.state == "DONE":
            self.finished = True

    # ------------------------------------------------------------------ window
    def view_image(self):
        with self._frame_cond:
            frame = self._frame                              # newest camera picture, shown at once
        with self._lock:
            dets = list(self.last_dets)
            lines = [f"{self.label}  {self.state}" + (f"  [{self.reason}]" if self.reason else ""),
                     f"start {len(self.start_rows)}/{self.N}   at s {len(self.half_rows)}/{self.N}",
                     (f"ToF {self.last_tof:.3f} m   " if self.last_tof is not None else "")
                     + (f"s {self.s_path:.3f}/{self.s_target:.3f} m" if self.s_target else "")]
        return None if frame is None else annotate(frame, dets, lines)

    def data(self) -> dict:
        with self._lock:
            return {"start_rows": list(self.start_rows), "half_rows": list(self.half_rows),
                    "tof_readings": list(self.tof_start), "s_o": self.s_o,
                    "alpha_px": self.calib.fx if self.calib else None,
                    "status": self.status, "reason": self.reason}


# ---------------------------------------------------------------------- entry point
def _init_ros():
    """rclpy without its own Ctrl-C handler, so zero speed can still be sent (Phase 4)."""
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()


def _spin(node, name):
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, name=name, daemon=True)
    thread.start()
    return executor, thread


def run_live(params: Params, label: str, run_dir: Path, show_view: bool = True) -> dict:
    _init_ros()
    node, spinners = None, []
    view, map_view_window = LiveView(enabled=show_view), LiveView(enabled=show_view, name="phase5 map")
    try:
        node = Run(params, label, run_dir)
        spinners = [_spin(node, "phase5_control"), _spin(node.camera_node, "phase5_camera")]
        node.start_detection_thread()
        printed, map_t, map_version = 0, 0.0, -1

        def windows(force_map=False):
            nonlocal map_t, map_version
            keys = [view.show(node.view_image())]
            now = time.time()
            if force_map or (now - map_t >= 0.5 and node.map_version != map_version):
                map_t, map_version = now, node.map_version
                keys.append(map_view_window.show(node.map_image()))
            else:
                keys.append(map_view_window.show(None))
            return keys

        while not node.finished:
            if any(k in (ord("q"), 27) for k in windows()):
                node.request_stop("q pressed")
            for line in node.lines[printed:]:
                print(line, flush=True)
            printed = len(node.lines)
            time.sleep(0.03)
        for line in node.lines[printed:]:
            print(line, flush=True)
        if show_view and node.est is not None:              # keep the final live map on screen
            print("run finished: final live map shown; press a key in a window, Ctrl-C or wait 30 s", flush=True)
            windows(force_map=True)
            t_end = time.time() + 30.0
            while time.time() < t_end and not any(k is not None for k in windows()):
                time.sleep(0.05)
        return node.data()
    except KeyboardInterrupt:
        if node is not None:
            node.request_stop("Ctrl-C")
            return node.data()
        raise
    finally:
        if node is not None:
            node.halt()
            node.stop_detection_thread()
        view.close()
        for executor, _ in spinners:
            executor.shutdown(timeout_sec=1.0)
        for _, thread in spinners:
            thread.join(timeout=2.0)
        if node is not None:
            node.camera_node.destroy_node()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
