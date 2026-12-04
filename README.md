# rm_phase5_map: mapping three tags with bearings, one range and odometry

SCE 672 Advanced Robotics, KFUPM, Project Phase 5 ("Mapping Three Tags Using Bearing and Range").
A RoboMaster EP Core looks at three AprilTags on a line ahead of it, drives halfway towards the
middle one and looks again. From the camera bearings at the two stops, one time-of-flight (ToF)
range and the wheel odometry, the four-state Kalman filter of the project brief estimates where
Tags 2 and 3 sit relative to Tag 1 and the three distances between the tags, with their
uncertainty.

Author: Mohd Kaamil Mohd Anis Shaikh (g202527450). Instructor: Prof. Aamer Iqbal Bhatti.

## Quick start

Ubuntu 24.04, ROS 2 Jazzy, the `robomaster_ros` driver used in Phases 3 and 4, OpenCV with
`cv2.aruco`, NumPy, PyYAML, matplotlib and `cv_bridge`.

```bash
cd ~/ros2_ws/src && git clone <this repository> phase5
cd ~/ros2_ws && colcon build --packages-select rm_phase5_map --symlink-install
source install/setup.bash
python3 -m pytest src/phase5/tests          # 23 tests; no robot or ROS graph needed
ros2 launch rm_phase5_map phase5.launch.py run:=t1
```

The launch file starts the driver as well (`start_driver:=false` if it already runs). Place the
robot with its front guard 2.0 m from the board, aimed at Tag 1, with all three tags in the
picture. q or Esc in a window, or Ctrl-C, stops the robot.

## What one run does

1. Takes 200 pictures in which all three tags are found and logs the ToF readings (step 1).
2. Computes D_r = r + 0.115 m and drives straight towards Tag 1 until the odometry reads
   s = D_r/2. It refuses to drive when D_r is outside 1.6 to 2.6 m.
3. Waits until the wheels are at rest, switches the wheel motors off (driver service
   `engage_wheels`) and takes 200 pictures at s (step 2).
4. Runs Stages 2 to 5 of the filter and saves the map. A second window, `phase5 map`, shows the
   estimate updating live during the pictures at s.

| Command | Purpose |
|---|---|
| `ros2 launch rm_phase5_map phase5.launch.py run:=t1` | one trial |
| `ros2 launch rm_phase5_map phase5.launch.py stage:=5` | Stages 2 to 5 again for every finished trial |
| `ros2 launch rm_phase5_map phase5.launch.py score:=0.740,0.860,1.600` | errors against the tape-measured d12, d13, d23 (m) |

The same steps run without ROS launch as `python3 -m rm_phase5_map run t1`, `... stage5` and
`... score 0.740 0.860 1.600`.

## Method

| Step | Implementation |
|---|---|
| Bearing (N2) | tag centre at the crossing of its diagonals, undistorted with the Phase 4 calibration scaled to 1280x720 (alpha = 630.182 px); beta = atan2(-x_n, 1), left positive |
| Tags | in each picture the three tags are taken left to right as Tag 2, Tag 1, Tag 3 |
| Relative bearings (K4, K5) | z1 = beta2 - beta1, z2 = beta3 - beta1 at the start; z3 = beta4 - beta1, z4 = beta5 - beta1 at s; each inside one picture, wrapped |
| Range (K2) | D_r = r + dx, dx = 0.115 m (ToF 15 mm, camera 130 mm behind the front guard) |
| Noise (N1 to N8) | from the five calibration runs in `results/calibration`: sigma_rel = sqrt(2)/alpha = 0.002244 rad (the measured spread was below this floor), sigma_s = 0.054 m (rms of five taped drives); sigma_r = 5 % of each reading |
| Filter (K6 to K24) | x = (D, s, y2, y3); D and s start from the range and the odometry, once each; one relative bearing per update, gate d^2 > 3.84; readings in passes as in the brief's worked example (start Tag 2, start Tag 3, Tag 2 at s, Tag 3 at s of picture k) |
| Map (K25 to K29) | d12, d13, d23 with sigma (cross term kept in sigma23), D - D_r and s - s_o, mean d^2 and rejections, 95 % ellipses |

`rm_phase5_map/estimator.py` holds K11 to K24 as one function, `kalman_step`.
`tests/test_estimator.py` reproduces every number of the worked example in the brief: the first
update in full and the table after 1, 10 and 100 passes.

## Results of the five trials

Tape-measured centre-to-centre distances: d12 = 0.740 m, d13 = 0.860 m, d23 = 1.600 m. The
filter never uses them.

| Trial | D (m) | s (m) | d12 (m) | d13 (m) | d23 (m) |
|---|---|---|---|---|---|
| t1 | 2.236 ± 0.066 | 1.035 ± 0.031 | 0.773 ± 0.023 | 0.878 ± 0.026 | 1.651 ± 0.049 |
| t2 | 2.255 ± 0.067 | 1.052 ± 0.031 | 0.779 ± 0.023 | 0.887 ± 0.026 | 1.666 ± 0.050 |
| t3 | 2.252 ± 0.063 | 1.029 ± 0.029 | 0.779 ± 0.022 | 0.890 ± 0.025 | 1.669 ± 0.047 |
| t4 | 2.223 ± 0.060 | 1.003 ± 0.027 | 0.774 ± 0.021 | 0.879 ± 0.024 | 1.653 ± 0.045 |
| t5 | 2.230 ± 0.065 | 1.025 ± 0.030 | 0.770 ± 0.022 | 0.876 ± 0.025 | 1.646 ± 0.048 |

| Pair | Mean absolute error (m) | Range of errors (m) | Mean error (m) |
|---|---|---|---|
| 1-2 | 0.035 | +0.030 to +0.039 | +0.035 |
| 1-3 | 0.022 | +0.016 to +0.030 | +0.022 |
| 2-3 | 0.057 | +0.046 to +0.069 | +0.057 |

All fifteen errors are positive, so the map is too large by 2.6 to 4.7 %: a scale error from
the range or the odometry rather than noise.

## Repository layout

```
config/          parameters, Phase 4 camera calibration (640x360) and its 720p version
launch/          phase5.launch.py (run, stage, score), phase5_driver.launch.py (720p driver)
rm_phase5_map/   live.py (robot run), vision.py, measure.py, estimator.py (Stages 2-5, map),
                 results.py (steps 3-4, Stage 1, scoring), phase5.py (command line)
tests/           worked example, maths, vision, results and the run's state machine
results/         calibration/t1-t5 and trials t1-t5: summary.json, start.csv, halfway.csv;
                 for the trials also stage2.json, updates.csv (every reading), estimate.json,
                 map.png; score.json and score.csv
```

The pictures of each run (`start/NNN.jpg`, `halfway/NNN.jpg`) are not in the repository because
of their size; the `picture` column of the CSV files gives their numbers.
