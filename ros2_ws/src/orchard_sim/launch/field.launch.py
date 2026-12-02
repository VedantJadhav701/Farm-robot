"""Full field mission through ROS 2: sim + safety + perception + brain + memory + arm + mission.

Simulated time only. `realtime_factor` < 1 slows the simulation so System 1 on a CPU keeps up
(every node runs on /clock, so behaviour is unchanged, only the wall time grows).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    L = LaunchConfiguration
    sim_time = {"use_sim_time": True}
    return LaunchDescription([
        DeclareLaunchArgument("sim_config", default_value=""),
        DeclareLaunchArgument("camera_hz", default_value="10.0"),
        DeclareLaunchArgument("realtime_factor", default_value="0.5"),
        DeclareLaunchArgument("ollama_url", default_value="http://localhost:11434/api/generate"),
        DeclareLaunchArgument("memory_db_path", default_value="/tmp/orchard_field/crop_memory.db"),
        DeclareLaunchArgument("log_path", default_value="/tmp/orchard_field/mission_log.jsonl"),
        Node(package="orchard_sim", executable="sim_bridge_node", output="screen",
             parameters=[{"camera_hz": L("camera_hz"), "sim_config": L("sim_config"),
                          "realtime_factor": L("realtime_factor")}]),
        Node(package="orchard_safety", executable="safety_node", output="screen", parameters=[sim_time]),
        Node(package="orchard_perception", executable="perception_node", output="screen",
             parameters=[{"sim_config": L("sim_config"), "camera": "left"}]),
        Node(package="orchard_brain", executable="brain_node", output="screen",
             parameters=[{"ollama_url": L("ollama_url"), "memory_db_path": L("memory_db_path")}]),
        Node(package="orchard_memory", executable="memory_node", output="screen",
             parameters=[{"memory_db_path": L("memory_db_path")}]),
        Node(package="orchard_arm", executable="arm_node", output="screen"),
        Node(package="orchard_mission", executable="mission_node", output="screen",
             parameters=[{"sim_config": L("sim_config"), "log_path": L("log_path")}]),
    ])
