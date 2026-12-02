"""MuJoCo orchard + safety + System 1 (perception_node) + System 2 (brain_node), on sim time."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    sim_time = {"use_sim_time": True}
    cfg = LaunchConfiguration("sim_config")
    return LaunchDescription([
        DeclareLaunchArgument("sim_config", default_value=""),
        DeclareLaunchArgument("camera_hz", default_value="5.0"),
        DeclareLaunchArgument("ollama_url", default_value="http://localhost:11434/api/generate"),
        Node(package="orchard_sim", executable="sim_bridge_node", output="screen",
             parameters=[{"camera_hz": LaunchConfiguration("camera_hz"), "sim_config": cfg}]),
        Node(package="orchard_safety", executable="safety_node", output="screen", parameters=[sim_time]),
        Node(package="orchard_perception", executable="perception_node", output="screen",
             parameters=[{"sim_config": cfg, "camera": "left"}]),
        Node(package="orchard_brain", executable="brain_node", output="screen",
             parameters=[{"ollama_url": LaunchConfiguration("ollama_url")}]),
    ])
