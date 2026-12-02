"""
arm_node — pour arm (IK + servo) as a ROS 2 node
================================================
Services                      Subscribes                       Publishes
  /arm/command ArmCommand       /odom            Odometry        /arm/joint_command   Float64MultiArray (6)
    POUR (trunk base, odom)     /arm/joint_states JointState     /arm/nozzle_error_cm Float32 (G2 input;
    STOW                        (encoders)                         only while POUR and measurable)
The arm never decides to pour: safety_node enables it (base stopped) and opens the pump.
Nozzle error = pour target - forward kinematics(encoders) placed by odometry; never sim truth.
"""

import os
import sys
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, Float64MultiArray

from orchard_interfaces.srv import ArmCommand

from .arm_core import ArmCore

JOINTS = ("joint_1_yaw", "joint_2_shoulder", "joint_3_elbow",
          "joint_4_forearm_roll", "joint_5_wrist_pitch", "joint_6_wrist_roll")


def repo_root() -> Path:
    env = os.environ.get("ORCHARD_REPO")
    if env:
        return Path(env)
    for p in Path(__file__).resolve().parents:
        if (p / "src" / "control" / "kinematics.py").exists():
            return p
    raise RuntimeError("Set ORCHARD_REPO to the physical-ai-robotics-venture checkout")


class ArmNode(Node):
    def __init__(self):
        super().__init__("arm_node", parameter_overrides=[Parameter("use_sim_time", value=True)])
        sys.path.insert(0, str(repo_root()))
        from src.control.kinematics import ArmKinematics
        self.core = ArmCore(ArmKinematics())
        self.pose, self.q_meas = None, None
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, "/odom", self._odom, qos)
        self.create_subscription(JointState, "/arm/joint_states", self._js, 10)
        self.pub_q = self.create_publisher(Float64MultiArray, "/arm/joint_command", 10)
        self.pub_err = self.create_publisher(Float32, "/arm/nozzle_error_cm", 10)
        self.create_service(ArmCommand, "/arm/command", self._command)
        self.create_timer(1.0 / 30.0, self._tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = ((p.x, p.y, p.z), (q.w, q.x, q.y, q.z))

    def _js(self, m):
        idx = {n: i for i, n in enumerate(m.name)}
        if all(n in idx for n in JOINTS):
            self.q_meas = np.array([m.position[idx[n]] for n in JOINTS])

    def _command(self, req, res):
        if req.mode == "POUR":
            if self.pose is None or self.q_meas is None:
                res.accepted, res.reason = False, "no odometry or joint states yet"
                return res
            self.core.command_pour((req.trunk_base.x, req.trunk_base.y, req.trunk_base.z), self.now())
        elif req.mode == "STOW":
            self.core.command_stow(self.now())
        else:
            res.accepted, res.reason = False, f"unknown mode {req.mode}"
            return res
        res.accepted, res.reason = True, req.mode
        self.get_logger().info(f"arm {req.mode}")
        return res

    def _tick(self):
        if self.pose is None or self.q_meas is None:
            return
        q_cmd, err = self.core.step(self.now(), self.pose[0], self.pose[1], self.q_meas)
        self.pub_q.publish(Float64MultiArray(data=[float(v) for v in q_cmd]))
        if err is not None:
            self.pub_err.publish(Float32(data=float(err)))


def main():
    rclpy.init()
    node = ArmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
