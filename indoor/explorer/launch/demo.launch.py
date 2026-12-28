"""A simulated robot explores a floor on its own. No robot and no GPU needed.

``ros2 launch explorer demo.launch.py rviz:=true rate:=3.0``

With ``people:=$(ros2 pkg prefix --share explorer)/floors/people_202.txt`` it has a camera and looks for them.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, NotEqualsSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    share = get_package_share_directory("explorer")
    floor = os.path.join(share, "floors", "floor_202.pgm")
    return LaunchDescription(
        [
            DeclareLaunchArgument("floor", default_value=floor, description="an image of indoor/scripts/make_floor.py"),
            DeclareLaunchArgument("people", default_value="", description="who is there, from the same script"),
            DeclareLaunchArgument("rate", default_value="1.0", description="how many times faster than a real robot"),
            DeclareLaunchArgument("rviz", default_value="false", description="watch it in RViz"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(share, "launch", "explorer.launch.py")),
                launch_arguments={
                    "use_sim_time": "true",
                    "camera": NotEqualsSubstitution(LaunchConfiguration("people"), ""),
                }.items(),
            ),
            Node(
                package="explorer",
                executable="simulated_robot",
                output="screen",
                parameters=[
                    {
                        "floor": ParameterValue(LaunchConfiguration("floor"), value_type=str),
                        "people": ParameterValue(LaunchConfiguration("people"), value_type=str),
                        "rate": ParameterValue(LaunchConfiguration("rate"), value_type=float),
                    }
                ],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", os.path.join(share, "rviz", "explorer.rviz")],
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
        ]
    )
