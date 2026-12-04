"""RoboMaster EP driver for Phase 5: the Phase 4 settings, with the 720p stream the brief asks for.

720p (video_resolution 720): the Phase 4 calibration was made at 640x360; the same camera at
1280x720 is the same picture scaled by 2, so config/camera_calibration_720.yaml is that file with
K doubled (the driver publishes it as camera_info; the Phase 5 code scales the 640x360 file itself).
Keep the arm in the Phase 3/4 pose: the camera and ToF positions depend on it.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_xml.launch_description_sources import XMLLaunchDescriptionSource


def generate_launch_description():
    share = get_package_share_directory("rm_phase5_map")
    driver_share = get_package_share_directory("robomaster_ros")
    cfg = LaunchConfiguration
    arguments = [
        DeclareLaunchArgument("driver_python", default_value=os.path.expanduser("~/rm_venv/bin/python3"),
                              description="Interpreter that has the robomaster SDK (as Phases 3-4)"),
        DeclareLaunchArgument("video_resolution", default_value="720",
                              description="360, 540 or 720 (the brief asks for 720)"),
        DeclareLaunchArgument("camera_calibration_file",
                              default_value=os.path.join(share, "config", "camera_calibration_720.yaml")),
        DeclareLaunchArgument("video_low_latency", default_value="true"),
    ]
    driver = IncludeLaunchDescription(
        XMLLaunchDescriptionSource(os.path.join(driver_share, "launch", "ep.launch")),
        launch_arguments={
            "name": "", "driver_prefix": cfg("driver_python"), "model": "ep", "conn_type": "ap",
            "tof_0": "true", "arm": "true", "arm_rate": "5", "camera": "true",
            "video_raw": "1", "video_ffmpeg": "0", "video_resolution": cfg("video_resolution"),
            "video_low_latency": cfg("video_low_latency"), "video_stats_period_s": "5.0",
            "camera_calibration_file": cfg("camera_calibration_file"),
            "with_model_description": "true", "chassis_timeout": "0.45",
            "chassis_odom_twist_in_odom": "false",
        }.items())
    return LaunchDescription(arguments + [driver])
