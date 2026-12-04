"""Phase 5: one run, or the tape of a run's travel.

    ros2 launch rm_phase5_map phase5.launch.py run:=t1                 one run
    ros2 launch rm_phase5_map phase5.launch.py run:=t1 travel:=0.985   taped travel of t1
    ros2 launch rm_phase5_map phase5.launch.py stage:=2                Stage 2 for every run
    ros2 launch rm_phase5_map phase5.launch.py stage:=5                Stages 2-5 for every run
    ros2 launch rm_phase5_map phase5.launch.py score:=0.740,0.860,1.600   tape d12,d13,d23: errors

A run starts the driver too (start_driver:=false if it already runs); the launch ends when the
run ends.
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _plan(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context).strip()

    run, travel, stage, tape = arg("run"), arg("travel"), arg("stage"), arg("score")
    cmd = [arg("python"), "-u", "-m", "rm_phase5_map"]
    if tape:
        cmd += ["score"] + tape.replace(",", " ").split()
    elif stage:
        cmd += [f"stage{stage}"]
    elif not run:
        raise RuntimeError("give run:=t1 (and travel:=<metres> to store its taped travel), or stage:=2 / 5")
    elif travel:
        cmd += ["travel", run, travel]
    else:
        cmd += ["run", run] + ([] if arg("view").lower() in ("true", "1", "yes") else ["--no-view"])
    phase5 = ExecuteProcess(cmd=cmd, name="phase5", output="screen", emulate_tty=True)
    actions = []
    if run and not travel and not stage and not tape and arg("start_driver").lower() in ("true", "1", "yes"):
        driver = os.path.join(get_package_share_directory("rm_phase5_map"), "launch",
                              "phase5_driver.launch.py")
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(driver)))
    actions += [phase5, RegisterEventHandler(OnProcessExit(
        target_action=phase5, on_exit=[EmitEvent(event=Shutdown(reason="phase5 finished"))]))]
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("run", default_value="", description="run label, e.g. t1"),
        DeclareLaunchArgument("travel", default_value="", description="taped travel of that run, m"),
        DeclareLaunchArgument("stage", default_value="", description="2: Stage 2, 5: Stages 2-5 for every run"),
        DeclareLaunchArgument("score", default_value="", description="tape-measured d12,d13,d23 in m"),
        DeclareLaunchArgument("view", default_value="true", description="camera window"),
        DeclareLaunchArgument("start_driver", default_value="true"),
        DeclareLaunchArgument("python", default_value=sys.executable),
        OpaqueFunction(function=_plan),
    ])
