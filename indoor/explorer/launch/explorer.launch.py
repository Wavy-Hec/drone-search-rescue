"""The SLAM and the explorer, for a robot that publishes ``scan`` and its odometry on tf, and listens to ``cmd_vel``.

``ros2 launch explorer explorer.launch.py front:=0.3 side:=0.2 speed:=0.3``

With ``camera:=true`` it also looks for people. Then a detector has to publish ``detections``.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    slam = os.path.join(get_package_share_directory("lidar_slam"), "launch", "lidar_slam.launch.py")
    both = {
        "use_sim_time": ("false", "take the time from /clock (a simulator)"),
        "scan": ("scan", "topic of the laser"),
        "base_frame": ("base_link", "frame of the robot"),
    }
    robot = {
        "front": ("0.45", "from the middle of the robot to its front, and to its rear [m]"),
        "side": ("0.22", "and to either side [m]"),
        "narrow": ("0.35", "it fits where the walls are farther than this from its middle: at least side + 0.06 [m]"),
        "speed": ("0.5", "[m/s]"),
        "turn_rate": ("1.0", "[rad/s]"),
        "sideways": ("0.0", "a robot with legs may step sideways, so fast [m/s]"),
    }
    camera = DeclareLaunchArgument("camera", default_value="false", description="look for people, too")
    chosen = {name: LaunchConfiguration(name) for name in both}
    return LaunchDescription(
        [
            DeclareLaunchArgument(name, default_value=value, description=text)
            for name, (value, text) in {**both, **robot}.items()
        ]
        + [
            camera,
            IncludeLaunchDescription(PythonLaunchDescriptionSource(slam), launch_arguments=chosen.items()),
            Node(
                package="explorer",
                executable="explorer_node",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": ParameterValue(chosen["use_sim_time"], value_type=bool),
                        "base_frame": chosen["base_frame"],
                        "camera": ParameterValue(LaunchConfiguration("camera"), value_type=bool),
                        **{name: ParameterValue(LaunchConfiguration(name), value_type=float) for name in robot},
                    }
                ],
                remappings=[("scan", chosen["scan"])],
            ),
        ]
    )
