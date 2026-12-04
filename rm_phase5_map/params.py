"""Parameters of Phase 5, read from config/phase5_params.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

import yaml

SOURCE_FILE = Path(__file__).resolve().parent.parent / "config" / "phase5_params.yaml"


@dataclass
class RunCfg:
    dx_m: float = 0.115                   # K2: D_r = r + dx (ToF 0.115 m ahead of the camera)
    frames_per_burst: int = 200           # steps 1 and 2


@dataclass
class CameraCfg:
    calibration_file: str = "camera_calibration.yaml"   # Phase 4, relative to the parameter file
    tag_family: str = "tag36h11"


@dataclass
class MotionCfg:
    max_speed_mps: float = 0.10
    accel_mps2: float = 0.15
    decel_mps2: float = 0.10
    min_speed_mps: float = 0.02
    stop_tolerance_m: float = 0.003
    control_rate_hz: float = 20.0
    settle_timeout_s: float = 3.0
    odom_timeout_s: float = 1.0
    stationary_linear_mps: float = 0.01
    stationary_angular_radps: float = 0.06


@dataclass
class TopicsCfg:
    wheel_topic: str = "joint_states_p"
    image_topic: str = "camera/image_color"
    tof_topic: str = "range_0"
    cmd_topic: str = "cmd_vel"
    engage_service: str = "engage_wheels"   # driver: wheel motors on (true) / off (false)


@dataclass
class OutputCfg:
    results_dir: str = "~/ros2_ws/src/phase5/results"


@dataclass
class Params:
    run: RunCfg = field(default_factory=RunCfg)
    camera: CameraCfg = field(default_factory=CameraCfg)
    motion: MotionCfg = field(default_factory=MotionCfg)
    topics: TopicsCfg = field(default_factory=TopicsCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    source_file: Optional[Path] = None

    @property
    def results_dir(self) -> Path:
        return Path(self.output.results_dir).expanduser()

    @property
    def calibration_path(self) -> Path:
        p = Path(self.camera.calibration_file).expanduser()
        if not p.is_absolute() and self.source_file is not None:
            p = self.source_file.parent / p
        return p


def default_config_path() -> Path:
    """The source tree first (--symlink-install build), then the installed share directory."""
    if SOURCE_FILE.is_file():
        return SOURCE_FILE
    try:
        from ament_index_python.packages import get_package_share_directory
        installed = Path(get_package_share_directory("rm_phase5_map")) / "config" / "phase5_params.yaml"
        if installed.is_file():
            return installed
    except Exception:
        pass
    return SOURCE_FILE


def _section(cls, data):
    obj = cls()
    known = {f.name for f in fields(cls)}
    for key, value in (data or {}).items():
        if key not in known:
            raise ValueError(f"unknown parameter {key!r} in {cls.__name__}")
        setattr(obj, key, value)
    return obj


def load_params(path=None) -> Params:
    path = Path(path).expanduser() if path else default_config_path()
    with open(path) as stream:
        data = yaml.safe_load(stream) or {}
    unknown = set(data) - {"run", "camera", "motion", "topics", "output"}
    if unknown:
        raise ValueError(f"unknown parameter section(s): {sorted(unknown)}")
    return Params(run=_section(RunCfg, data.get("run")), camera=_section(CameraCfg, data.get("camera")),
                  motion=_section(MotionCfg, data.get("motion")), topics=_section(TopicsCfg, data.get("topics")),
                  output=_section(OutputCfg, data.get("output")), source_file=path.resolve())
