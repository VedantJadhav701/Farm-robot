"""
drive_check — step-2 acceptance check: drive the simulated rover THROUGH the safety node.

Sends /cmd_vel_request (as the mission node will), then an e-stop, and reports:
  - distance driven and mean speed while commanded (expect ~speed x time)
  - that the rover stops within 1 s of the e-stop and /cmd_vel stays zero afterwards
Exit code 0 = pass.
"""

import math
import sys

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from orchard_interfaces.msg import SafetyState


class DriveCheck(Node):
    def __init__(self):
        super().__init__("drive_check", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.speed = self.declare_parameter("speed", 0.4).value
        self.drive_s = self.declare_parameter("drive_s", 5.0).value
        self.req = self.create_publisher(Twist, "/cmd_vel_request", 10)
        self.estop = self.create_publisher(Bool, "/safety/estop", 10)
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, "/odom", self._odom, qos)
        self.create_subscription(Twist, "/cmd_vel", self._cmd, 10)
        self.create_subscription(SafetyState, "/safety/state", self._state, 10)
        self.pose, self.v, self.state, self.cmd_after_stop = None, 0.0, None, []
        self.t0 = self.start_xy = self.stop_t = None
        self.phase, self.result = "wait", None
        self.create_timer(0.05, self._tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom(self, m):
        self.pose, self.v = (m.pose.pose.position.x, m.pose.pose.position.y), m.twist.twist.linear.x

    def _cmd(self, m):
        # Commands already in flight when the e-stop was sent are allowed; after a 0.3 s grace
        # period every /cmd_vel must be zero.
        if self.phase == "stopped" and self.now() - self.stop_t > 0.3:
            self.cmd_after_stop.append(m.linear.x)

    def _state(self, m):
        self.state = m

    def _tick(self):
        t = self.now()
        if self.phase == "wait":
            if self.pose is not None and self.state is not None and t > 1.0:
                self.phase, self.t0, self.start_xy = "drive", t, self.pose
                self.get_logger().info(f"driving at {self.speed} m/s for {self.drive_s} s (safety state {self.state.state})")
            return
        if self.phase == "drive":
            tw = Twist()
            tw.linear.x = self.speed
            self.req.publish(tw)
            if t - self.t0 >= self.drive_s:
                self.dist = math.dist(self.pose, self.start_xy)
                self.estop.publish(Bool(data=True))
                self.phase, self.stop_t = "stopped", t
            return
        if self.phase == "stopped":
            tw = Twist()
            tw.linear.x = self.speed                     # keep requesting: safety must refuse
            self.req.publish(tw)
            if t - self.stop_t >= 2.0:
                ok_dist = self.dist > 0.6 * self.speed * self.drive_s
                ok_stop = abs(self.v) < 0.05 and all(c == 0.0 for c in self.cmd_after_stop)
                ok_state = self.state is not None and self.state.state == "ESTOP"
                self.get_logger().info(
                    f"distance {self.dist:.2f} m (expected ~{self.speed * self.drive_s:.1f}), speed after e-stop "
                    f"{self.v:.3f} m/s, /cmd_vel >0.3 s after e-stop max {max(self.cmd_after_stop or [0.0]):.2f}, "
                    f"safety state {self.state.state if self.state else None}")
                self.result = ok_dist and ok_stop and ok_state
                self.get_logger().info("DRIVE CHECK " + ("PASS" if self.result else "FAIL"))
                self.phase = "done"


def main():
    rclpy.init()
    n = DriveCheck()
    while rclpy.ok() and n.result is None:
        rclpy.spin_once(n, timeout_sec=0.1)
    ok = bool(n.result)
    n.destroy_node()
    rclpy.try_shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
