"""Starts the four nodes.   ros2 launch get_home_robot mission.launch.py problem:="path blocked" building:=1003 speed:=2.0"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    number = lambda name, kind: ParameterValue(LaunchConfiguration(name), value_type=kind)
    body = Node(package="get_home_robot", executable="body", output="screen",
                parameters=[{"problem": number("problem", str), "building": number("building", int), "speed": number("speed", float), "seed": number("seed", int)}])
    return LaunchDescription([
        DeclareLaunchArgument("problem", default_value="dead back left knee motor"), DeclareLaunchArgument("building", default_value="1003"),
        DeclareLaunchArgument("speed", default_value="1.0"), DeclareLaunchArgument("seed", default_value="0"),
        body, *(Node(package="get_home_robot", executable=name, output="screen", parameters=[{"building": number("building", int)}] if name == "mind" else []) for name in ("walker", "feeling", "mind")),
        RegisterEventHandler(OnProcessExit(target_action=body, on_exit=[EmitEvent(event=Shutdown(reason="mission over"))])),
    ])
