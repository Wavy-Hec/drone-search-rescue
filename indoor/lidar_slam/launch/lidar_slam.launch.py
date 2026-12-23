"""The SLAM node. ``ros2 launch lidar_slam lidar_slam.launch.py use_sim_time:=true scan:=/front/scan``"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    arguments = {
        "use_sim_time": ("false", "take the time from /clock (a simulator or a bag)"),
        "scan": ("scan", "topic of the laser"),
        "base_frame": ("base_link", "frame of the robot"),
        "max_range": ("12.0", "longer rays are ignored [m]"),
    }
    return LaunchDescription(
        [
            DeclareLaunchArgument(name, default_value=value, description=text)
            for name, (value, text) in arguments.items()
        ]
        + [
            Node(
                package="lidar_slam",
                executable="lidar_slam_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
                        "base_frame": LaunchConfiguration("base_frame"),
                        "max_range": ParameterValue(LaunchConfiguration("max_range"), value_type=float),
                    }
                ],
                remappings=[("scan", LaunchConfiguration("scan"))],
            )
        ]
    )
