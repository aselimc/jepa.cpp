"""Start the embedding node, the planner node, or both: whichever is given a model."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, NotEqualsSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory("jepa_ros"), "config", "jepa.yaml")

    def node(executable, name, model, **kwargs):
        return Node(
            package="jepa_ros", executable=executable, name=name, output="screen",
            condition=IfCondition(NotEqualsSubstitution(LaunchConfiguration(model), "")),
            parameters=[LaunchConfiguration("params_file"),
                        {"model": ParameterValue(LaunchConfiguration(model), value_type=str)}],
            **kwargs)

    return LaunchDescription([
        DeclareLaunchArgument("model", default_value="", description="GGUF of the embedding node; empty = do not start it"),
        DeclareLaunchArgument("planner_model", default_value="", description="H-JEPA GGUF of the planner node; empty = do not start it"),
        DeclareLaunchArgument("image", default_value="image", description="topic the embedding node subscribes to"),
        DeclareLaunchArgument("params_file", default_value=config),
        node("embed_node", "jepa_embed", "model", remappings=[("image", LaunchConfiguration("image"))]),
        node("planner_node", "jepa_planner", "planner_model"),
    ])
