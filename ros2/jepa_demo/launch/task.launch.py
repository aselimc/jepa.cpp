"""The planner node with a task's settings, and the simulation that asks it."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory("jepa_demo"), "config")
    value = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument("task", default_value="cube", choices=["cube", "ant"]),
        DeclareLaunchArgument("model", description="cube_hjepa_l3 or ant_hjepa_l3 GGUF, matching the task"),
        DeclareLaunchArgument("episodes", default_value="[0]", description="which of the 50 tasks, e.g. [0,3,7]"),
        DeclareLaunchArgument("video", default_value="", description="write an mp4 here (needs ffmpeg)"),
        DeclareLaunchArgument("threads", default_value="0"),
        Node(package="jepa_ros", executable="planner_node", name="jepa_planner", output="screen",
             parameters=[PathJoinSubstitution([config, [value("task"), ".yaml"]]),
                         {"model": ParameterValue(value("model"), value_type=str),
                          "threads": ParameterValue(value("threads"), value_type=int)}]),
        Node(package="jepa_demo", executable="task_node", name="jepa_task", output="screen", on_exit=Shutdown(),
             parameters=[{"task": value("task"), "episodes": ParameterValue(value("episodes")),
                          "video": ParameterValue(value("video"), value_type=str)}]),
    ])
