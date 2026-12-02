"""MuJoCo orchard + safety supervisor. Everything runs on simulated time (/clock)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim_time = {"use_sim_time": True}
    return LaunchDescription([
        DeclareLaunchArgument("sim_config", default_value=""),
        DeclareLaunchArgument("camera_hz", default_value="5.0"),
        Node(package="orchard_sim", executable="sim_bridge_node", output="screen",
             parameters=[{"camera_hz": LaunchConfiguration("camera_hz"),
                          "sim_config": LaunchConfiguration("sim_config")}]),
        Node(package="orchard_safety", executable="safety_node", output="screen", parameters=[sim_time]),
    ])
