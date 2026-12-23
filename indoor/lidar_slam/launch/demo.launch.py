"""The SLAM on a recorded laser log, no robot needed.

``ros2 launch lidar_slam demo.launch.py log:=/tmp/logs/floor_103.log rate:=4.0 rviz:=true``
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    share = get_package_share_directory("lidar_slam")
    slam = os.path.join(share, "launch", "lidar_slam.launch.py")
    return LaunchDescription(
        [
            DeclareLaunchArgument("log", description="a log of indoor/scripts/make_lidar_log.py"),
            DeclareLaunchArgument("rate", default_value="1.0", description="how many times faster than the robot"),
            DeclareLaunchArgument("trajectory", default_value="", description="write the robot's poses to this file"),
            DeclareLaunchArgument("rviz", default_value="false", description="watch the map grow in RViz"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(slam), launch_arguments={"use_sim_time": "true"}.items()
            ),
            Node(
                package="lidar_slam",
                executable="play_log",
                output="screen",
                parameters=[
                    {
                        "log": ParameterValue(LaunchConfiguration("log"), value_type=str),
                        "rate": ParameterValue(LaunchConfiguration("rate"), value_type=float),
                        "trajectory": ParameterValue(LaunchConfiguration("trajectory"), value_type=str),
                    }
                ],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", os.path.join(share, "rviz", "slam.rviz")],
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
        ]
    )
